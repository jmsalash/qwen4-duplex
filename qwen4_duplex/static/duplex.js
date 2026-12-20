// qwen4-duplex browser client: microphone -> speech detection -> /api/turn -> gapless playback, with barge-in.
//
//   const dx = Duplex({ session, onState, onStatus, onUser, onTurn, onLevel, onInterrupted });
//   await dx.start();            // asks for the microphone (needs https or http://localhost)
//   dx.sendText('hello');        dx.stopPlayback();      dx.setMode('handsfree' | 'ptt');   dx.pttDown(); dx.pttUp();
//
// Speech detection: Silero VAD v6 (ONNX, runs in the page through onnxruntime-web, ~1 ms per 32 ms chunk) decides
// what is a human voice, so typing, coughs, clicks and fans don't start a turn. While the assistant is talking or
// thinking, sound must also be clearly louder than the room (its own voice leaking into the mic doesn't count),
// and a possible interruption only lowers the assistant's volume until enough real speech confirms it.
// Without the VAD model a simpler loudness + zero-crossing filter is used.
(function () {
const SENS = {   // p: speech probability; start/barge/min: seconds of speech; abs/k: loudness gate
  low:    { p: 0.7,  start: 0.25, barge: 0.6,  min: 0.35, abs: 0.03,  k: 5 },
  normal: { p: 0.5,  start: 0.18, barge: 0.4,  min: 0.25, abs: 0.02,  k: 4 },
  high:   { p: 0.35, start: 0.12, barge: 0.3,  min: 0.15, abs: 0.012, k: 3.2 } };
const END_SILENCE = 1.0;          // seconds of silence that end a message (people pause mid-request)
const PREROLL = 0.6, MAX_UTTERANCE = 30, CHUNK_S = 512 / 16000;

window.Duplex = function (opt = {}) {
  const cb = { onState() {}, onStatus() {}, onUser() {}, onTurn() { return {}; }, onLevel() {}, onInterrupted() {}, ...opt };
  const endpoint = opt.endpoint || '/api/turn', vadBase = opt.vadBase || '/static/vad/';
  let session = opt.session || 'default', sens = opt.sensitivity || 'normal', handsfree = opt.handsfree !== false;
  let mode = 'muted', micOn = false;
  let ac, outGain, analyser, mic, proc, inRate = 48000, FRAME_S = 2048 / 48000;
  let playEnd = 0, sources = [], controller = null;
  let floor = 0.004, silent = 0, rec = null, preroll = [], recSpeech = 0, tentative = false, recent = [], loud = false, ptt = false;
  let vad = null, vadPending = [], vadRunning = false, rsPhase = 0;
  const setState = s => { mode = s; cb.onState(s); };
  const speaking = () => sources.length > 0;
  const busy = () => speaking() || mode === 'thinking' || mode === 'working';
  const cfg = () => SENS[sens] || SENS.normal;
  const idle = () => { setState(micOn ? 'idle' : 'muted');
    cb.onStatus(micOn ? (handsfree ? 'Listening… just talk.' : 'Hold the button and talk.') : 'Microphone off.'); };

  async function ensureAudio() {
    if (!ac) {
      ac = new (window.AudioContext || window.webkitAudioContext)();
      outGain = ac.createGain(); analyser = ac.createAnalyser(); analyser.fftSize = 512;
      outGain.connect(analyser); analyser.connect(ac.destination);
    }
    if (ac.state === 'suspended') await ac.resume();
  }
  async function start() {
    await ensureAudio();
    if (!mic) {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: {
        echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
      mic = ac.createMediaStreamSource(stream);
      proc = ac.createScriptProcessor(2048, 1, 1);
      proc.onaudioprocess = e => onMicFrame(new Float32Array(e.inputBuffer.getChannelData(0)));
      const sink = ac.createGain(); sink.gain.value = 0;          // keeps the processor running, silently
      mic.connect(proc); proc.connect(sink); sink.connect(ac.destination);
      inRate = ac.sampleRate; FRAME_S = 2048 / inRate;
      loadVad();
    }
    micOn = true; idle();
  }
  function stop() { micOn = false; rec = null; stopPlayback(); idle(); }

  // ---- playback ----
  function stopPlayback() {
    sources.forEach(s => { try { s.stop(); } catch (e) {} });
    sources = []; playEnd = 0;
    if (tentative) { tentative = false; rec = null; }
    if (outGain) { outGain.gain.cancelScheduledValues(0); outGain.gain.value = 1; }
    if (controller) { controller.abort(); controller = null; }
  }
  async function playWav(b64wav) {
    const bytes = Uint8Array.from(atob(b64wav), c => c.charCodeAt(0));
    const audio = await ac.decodeAudioData(bytes.buffer);
    const src = ac.createBufferSource(); src.buffer = audio; src.connect(outGain);
    const t = Math.max(ac.currentTime + 0.05, playEnd);
    src.start(t); playEnd = t + audio.duration; sources.push(src);
    if (mode !== 'listening') setState('speaking');
    src.onended = () => { sources = sources.filter(s => s !== src);
      if (!sources.length && !controller && mode === 'speaking') idle(); };
  }
  function outputLevel() {                         // 0..1, for a talking animation
    if (!analyser) return 0;
    const buf = new Float32Array(analyser.fftSize); analyser.getFloatTimeDomainData(buf);
    let s = 0; for (const v of buf) s += v * v; return Math.min(1, Math.sqrt(s / buf.length) * 6);
  }
  const duck = on => { if (outGain) outGain.gain.setTargetAtTime(on ? 0.2 : 1, ac.currentTime, 0.03); };

  // ---- speech detection ----
  async function loadVad() {
    try {
      if (!window.ort) await new Promise((ok, err) => { const sc = document.createElement('script');
        sc.src = vadBase + 'ort.wasm.min.js'; sc.onload = ok; sc.onerror = err; document.head.appendChild(sc); });
      ort.env.wasm.wasmPaths = vadBase; ort.env.wasm.numThreads = 1;
      const sess = await ort.InferenceSession.create(vadBase + 'silero_vad_v6.onnx', { executionProviders: ['wasm'] });
      const z = () => new ort.Tensor('float32', new Float32Array(128), [1, 1, 128]);
      vad = { sess, h: z(), c: z(), ctx: new Float32Array(64) };
    } catch (e) { console.warn('speech detector unavailable, using the loudness filter', e); vad = null; }
  }
  function to16k(x) {                              // box-filter decimation, enough for speech detection
    const r = inRate / 16000; let pos = rsPhase;
    while (pos + r <= x.length) { const a = Math.max(0, Math.floor(pos)), b = Math.floor(pos + r); let s = 0;
      for (let i = a; i < b; i++) s += x[i]; vadPending.push(s / Math.max(1, b - a)); pos += r; }
    rsPhase = pos - x.length;
  }
  async function vadPump() {
    if (vadRunning) return; vadRunning = true;
    try {
      while (vadPending.length >= 512) {
        const chunk = Float32Array.from(vadPending.splice(0, 512)), inp = new Float32Array(576);
        inp.set(vad.ctx); inp.set(chunk, 64); vad.ctx = chunk.slice(448);
        const r = await vad.sess.run({ input: new ort.Tensor('float32', inp, [1, 576]), h: vad.h, c: vad.c });
        vad.h = r.hn; vad.c = r.cn;
        onSpeechProb(r.speech_probs.data[0]);
      }
    } catch (e) { console.warn('speech detector failed', e); vad = null; }
    vadRunning = false;
  }
  function startRec(isBusy) {
    rec = [...preroll]; preroll = []; silent = 0; recent = []; tentative = isBusy;
    if (tentative) duck(true); else { setState('listening'); cb.onStatus('Listening…'); }
  }
  function confirmBarge() {
    tentative = false; duck(false); stopPlayback(); cb.onInterrupted();
    setState('listening'); cb.onStatus('Listening…');
  }
  function onSpeechProb(p) {                       // every 32 ms
    if (!micOn || ptt || !handsfree) return;
    const c = cfg(), b = busy(), isSpeech = p > c.p && (!b || loud);
    if (!rec) {
      recent.push(isSpeech); if (recent.length > Math.ceil(0.5 / CHUNK_S)) recent.shift();
      if (recent.filter(Boolean).length * CHUNK_S >= c.start * (b ? 1.4 : 1)) { startRec(b); recSpeech = c.start; }
    } else {
      if (isSpeech) recSpeech += CHUNK_S;
      silent = p < c.p * 0.7 ? silent + CHUNK_S : 0;
      if (tentative && recSpeech >= c.barge) confirmBarge();
      if (silent > END_SILENCE) finishUtterance();
    }
  }
  function onMicFrame(x) {
    let s = 0, z = 0;
    for (let i = 0; i < x.length; i++) { s += x[i] * x[i]; if (i && (x[i] >= 0) !== (x[i - 1] >= 0)) z++; }
    const rms = Math.sqrt(s / x.length), zcr = z / x.length;
    cb.onLevel(rms);
    if (!micOn) return;
    if (ptt) { rec.push(x); return; }
    if (!handsfree) return;
    const c = cfg(), b = busy();
    if (!rec) floor = rms < floor ? 0.9 * floor + 0.1 * rms : 0.995 * floor + 0.005 * rms;   // room level
    const thr = Math.max(c.abs, floor * c.k) * (b ? 1.8 : 1);
    loud = rms > thr;
    if (rec) { rec.push(x); if (rec.length * FRAME_S > MAX_UTTERANCE) finishUtterance(); }
    else { preroll.push(x); if (preroll.length > Math.ceil(PREROLL / FRAME_S)) preroll.shift(); }
    if (vad) { to16k(x); vadPump(); return; }
    const isVoice = loud && zcr < 0.2 * (48000 / inRate);            // fallback: loudness + voice-like pitch
    if (!rec) {
      recent.push(isVoice); if (recent.length > Math.ceil(0.4 / FRAME_S)) recent.shift();
      if (recent.filter(Boolean).length * FRAME_S >= c.start * (b ? 1.4 : 1)) { startRec(b); recSpeech = c.start; }
    } else {
      if (isVoice) recSpeech += FRAME_S;
      silent = rms > thr * 0.7 ? 0 : silent + FRAME_S;
      if (tentative && recSpeech >= c.barge) confirmBarge();
      if (silent > 0.7) finishUtterance();
    }
  }
  function finishUtterance(fromPtt = false) {
    if (!rec) return;
    const parts = rec, wasTentative = tentative, speech = recSpeech;
    rec = null; silent = 0; recSpeech = 0; tentative = false; recent = [];
    if (wasTentative) { duck(false); return; }        // a noise while busy: carry on as if nothing happened
    const { buf, sec } = toWav16k(parts, inRate);
    if (sec < 0.6 || (!fromPtt && speech < cfg().min)) { idle(); return; }
    cb.onUser({ audioSeconds: sec });
    send({ audio: b64(buf) });
  }

  // ---- a turn ----
  async function send(payload) {
    stopPlayback();
    setState('thinking'); cb.onStatus('Thinking…');
    const h = cb.onTurn() || {};
    const ctl = controller = new AbortController();
    const t0 = performance.now(); let firstAudio = null;
    try {
      const r = await fetch(endpoint, { method: 'POST', signal: ctl.signal,
        headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session, ...payload }) });
      const reader = r.body.getReader(), dec = new TextDecoder(); let rest = '';
      while (true) {
        const { value, done } = await reader.read(); if (done) break;
        rest += dec.decode(value, { stream: true });
        let k; while ((k = rest.indexOf('\n')) >= 0) {
          const line = rest.slice(0, k); rest = rest.slice(k + 1); if (!line) continue;
          const ev = JSON.parse(line);
          if (ev.t === 'text') h.text && h.text(ev.d);
          else if (ev.t === 'tool') { if (!speaking()) setState('working'); h.tool && h.tool(ev); }
          else if (ev.t === 'audio') {
            if (firstAudio === null) firstAudio = (performance.now() - t0) / 1000;
            cb.onStatus('Speaking… (talk to interrupt)'); await playWav(ev.wav); h.audio && h.audio(ev);
          } else if (ev.t === 'error') { setState('error'); cb.onStatus('Error: ' + ev.msg); h.error && h.error(ev.msg); }
          else if (ev.t === 'done') h.done && h.done({ ...ev, firstAudio });
          else h.other && h.other(ev);
        }
      }
    } catch (e) {
      if (e.name !== 'AbortError') { setState('error'); cb.onStatus('Error: ' + e.message); }
    } finally {
      if (controller === ctl) controller = null;
      if (!speaking() && (mode === 'thinking' || mode === 'working')) idle();
    }
  }
  async function sendText(text, extra = {}) { await ensureAudio().catch(() => {}); cb.onUser({ text }); return send({ text, ...extra }); }

  function toWav16k(parts, rate) {
    const n = parts.reduce((a, p) => a + p.length, 0), x = new Float32Array(n);
    let o = 0; for (const p of parts) { x.set(p, o); o += p.length; }
    const ratio = rate / 16000, m = Math.floor(n / ratio), pcm = new Int16Array(m);
    for (let i = 0; i < m; i++) {
      const a = Math.floor(i * ratio), b = Math.min(n, Math.floor((i + 1) * ratio));
      let s = 0; for (let j = a; j < b; j++) s += x[j];
      pcm[i] = Math.max(-1, Math.min(1, s / Math.max(1, b - a))) * 32767;
    }
    const buf = new ArrayBuffer(44 + pcm.length * 2), d = new DataView(buf);
    const w = (o, s) => [...s].forEach((c, i) => d.setUint8(o + i, c.charCodeAt(0)));
    w(0, 'RIFF'); d.setUint32(4, 36 + pcm.length * 2, true); w(8, 'WAVE'); w(12, 'fmt ');
    d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 1, true); d.setUint32(24, 16000, true);
    d.setUint32(28, 32000, true); d.setUint16(32, 2, true); d.setUint16(34, 16, true); w(36, 'data');
    d.setUint32(40, pcm.length * 2, true); new Int16Array(buf, 44).set(pcm);
    return { buf, sec: m / 16000 };
  }
  const b64 = buf => { let s = '', a = new Uint8Array(buf);
    for (let i = 0; i < a.length; i += 0x8000) s += String.fromCharCode(...a.subarray(i, i + 0x8000)); return btoa(s); };

  return {
    start, stop, send, sendText, stopPlayback, outputLevel,
    pttDown() { if (!micOn || handsfree) return; stopPlayback(); ptt = true; rec = []; setState('listening'); cb.onStatus('Listening…'); },
    pttUp() { if (!ptt) return; ptt = false; finishUtterance(true); },
    setHandsfree(on) { handsfree = !!on; rec = null; idle(); },
    setSensitivity(s) { sens = s; },
    setSession(s) { session = s; },
    get micOn() { return micOn; }, get state() { return mode; },
  };
};
})();
