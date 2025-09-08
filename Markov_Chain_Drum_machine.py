#!/usr/bin/env python
# coding: utf-8

# In[1]:


# cell 1
import os, json, subprocess, random, shutil, tempfile, warnings, time
from pathlib import Path
from collections import Counter, defaultdict
from io import BytesIO

import numpy as np
import librosa, soundfile as sf
from pydub import AudioSegment
from mido import MidiFile
from tqdm import tqdm
from IPython.display import Audio, display
import scipy.signal as ss

SR = 44_100
HOP_LENGTH = 512
BAR_GRIDS = {'4/4': 32, '3/4': 24, '6/8': 24}
VOICES = ['kick', 'snare', 'hat', 'cymbal', 'tom']
MARKOV_ORDER = 3
DEMUCS_MODEL = 'htdemucs_ft'
TMP_DIR = Path(tempfile.gettempdir()) / 'mir_backing'
OUTPUT_DIR = Path('outputs'); OUTPUT_DIR.mkdir(exist_ok=True)
warnings.filterwarnings('ignore', category=UserWarning, module='librosa')


# In[2]:


# cell 2
def _write_temp_wav(y, sr):
    TMP_DIR.mkdir(exist_ok=True)
    path = TMP_DIR / "demucs_in.wav"
    sf.write(path, y, sr)
    return path


def run_demucs(y, sr, model=DEMUCS_MODEL):
    try:
        in_path = _write_temp_wav(y, sr)
        out_root = TMP_DIR / "demucs_out"
        cmd = ["demucs", "-n", model, "-o", str(out_root), str(in_path)]
        subprocess.run(cmd, check=True, capture_output=True)
        drum_path = next((out_root / model / in_path.stem).glob("*drums*.wav"))
        drum, _ = librosa.load(drum_path, sr=sr, mono=True)
    except Exception as e:
        print("[Demucs] problem:", e, "\n→ using HPSS fallback")
        drum, _ = librosa.decompose.hpss(y)
    return drum


def _ndarray_to_segment(x, sr):
    TMP_DIR.mkdir(exist_ok=True)
    tmp = TMP_DIR / f"tmp_{np.random.randint(1e9)}.wav"
    sf.write(tmp, x.astype(np.float32), sr)
    seg = AudioSegment.from_wav(tmp)
    tmp.unlink(missing_ok=True)
    return seg


def _render_hat_noise(rng, sr=SR):
    dur = 0.15
    t = np.linspace(0, dur, int(sr * dur), False)
    white = rng.uniform(-1, 1, len(t))
    lp = np.convolve(white, np.ones(100) / 100, "same")
    hat = (white - lp) * np.exp(-t / 0.04) * 0.8
    return _ndarray_to_segment(hat, sr)


def _render_kick(sr=SR, rng=np.random):
    dur = 0.30
    n = int(round(sr * dur))
    t = np.linspace(0, dur, n, False)
    f0, f1 = rng.uniform(75, 85), rng.uniform(42, 48)
    sweep = np.sin(2 * np.pi * (f0 + (f1 - f0) * t / dur) * t)
    body = sweep * np.exp(-t / 0.25)
    raw_len = int(round(sr * 0.004))
    click = rng.uniform(-1, 1, raw_len)
    click = np.convolve(click, np.ones(200) / 200, "same")
    click_len = click.size
    if click_len < n:
        click = np.pad(click, (0, n - click_len))
    else:
        click = click[:n]
    click *= np.exp(-t / 0.002)
    hit = 0.9 * body + 0.3 * click * 10 ** (rng.uniform(-3, 3) / 20)
    return _ndarray_to_segment(hit, sr)


def _render_snare(sr=SR, rng=np.random):
    dur = 0.30
    t = np.linspace(0, dur, int(sr * dur), False)
    f = rng.uniform(160, 195)
    body = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.12)
    noise = rng.uniform(-1, 1, len(t))
    fc = rng.uniform(2200, 3200)
    b = np.exp(-2 * np.pi * fc / sr)
    a = 1 - b
    for i in range(1, len(noise)):
        noise[i] = a * noise[i] + b * noise[i - 1]
    sizzle = noise * np.exp(-t / 0.15)
    hit = 0.7 * body + 0.9 * sizzle * 10 ** (rng.uniform(-3, 3) / 20)
    return _ndarray_to_segment(hit, sr)


_TOM_PITCHES = {"low": 92, "mid": 125, "high": 170}


def _render_tom(sr=SR, rng=np.random, which="mid"):
    dur = 0.45
    t = np.linspace(0, dur, int(sr * dur), False)
    f = _TOM_PITCHES[which] * rng.uniform(0.94, 1.06)
    over = 1.5 * f
    body = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.35)
    overt = 0.5 * np.sin(2 * np.pi * over * t) * np.exp(-t / 0.25)
    tail = rng.uniform(-1, 1, len(t)) * 0.05 * np.exp(-t / 0.30)
    return _ndarray_to_segment(body + overt + tail, sr)


def _render_cymbal(sr=SR, rng=np.random, n_partials=8):
    dur = 0.9
    t = np.linspace(0, dur, int(sr * dur), False)
    base = rng.uniform(3000, 6000)
    sig = sum(
        np.sin(2 * np.pi * (base * i * rng.uniform(0.97, 1.03)) * t)
        for i in range(1, n_partials + 1)
    )
    sig /= n_partials
    env = np.exp(-t / 0.4)
    sig = sig * env + rng.uniform(-1, 1, len(t)) * 0.05 * env
    return _ndarray_to_segment(sig, sr)


def render_hit(voice, sr=SR, rng=np.random.default_rng()):
    if voice == "kick":
        return _render_kick(sr, rng)
    if voice == "snare":
        return _render_snare(sr, rng)
    if voice == "tom":
        which = rng.choice(["low", "mid", "high"])
        return _render_tom(sr, rng, which)
    if voice == "cymbal":
        return _render_cymbal(sr, rng)
    return _render_hat_noise(rng)


# In[4]:


# cell 3
AUDIO_PATH = Path("Desktop/Mac Test Dissy.wav")

if not AUDIO_PATH.exists():
    raise FileNotFoundError(f"Audio file not found: {AUDIO_PATH}")

print(f"Using audio file: {AUDIO_PATH.resolve()}")


# In[5]:


# cell 4
y, sr_native = librosa.load(AUDIO_PATH, sr=None, mono=False)

if y.ndim > 1:
    y = librosa.to_mono(y)

if sr_native != SR:
    y = librosa.resample(y, orig_sr=sr_native, target_sr=SR)
    sr = SR
else:
    sr = sr_native

duration = len(y) / sr
print(f"Loaded: {AUDIO_PATH.name}  |  {duration:.1f} s  |  {sr} Hz  |  mono")

display(Audio(y, rate=sr))


# In[6]:


# cell 5
tic = time.time()

temp_mix = _write_temp_wav(y, sr)

out_root = TMP_DIR / 'demucs_out'
out_root.mkdir(exist_ok=True)

cmd = ['demucs', '-n', DEMUCS_MODEL, '-o', str(out_root), str(temp_mix)]
print("Demucs command:", " ".join(cmd))
subprocess.run(cmd, check=True)

stem_dir = out_root / DEMUCS_MODEL / temp_mix.stem
drum_file = next(stem_dir.glob('*drums*.wav'))
drum_stem, _ = librosa.load(drum_file, sr=sr, mono=True)

elapsed = time.time() - tic
print(f"[Demucs] drum stem extracted in {elapsed:.1f} s  |  length = {len(drum_stem)/sr:.1f} s")

preview_len = min(len(drum_stem), sr * 10)
display(Audio(drum_stem[:preview_len], rate=sr))


# In[7]:


# cell 6
tempo_raw, beat_frames = librosa.beat.beat_track(
    y=drum_stem,
    sr=sr,
    hop_length=HOP_LENGTH,
    units='frames'
)

tempo = float(np.atleast_1d(tempo_raw)[0])

beat_times = librosa.frames_to_time(
    beat_frames,
    sr=sr,
    hop_length=HOP_LENGTH
)

print(f"Estimated global tempo: {tempo:.2f} BPM  |  {len(beat_times)} beats detected")

if len(beat_times) > 2:
    ibi = np.diff(beat_times)
    cv = np.std(ibi) / np.mean(ibi)
    tempo_conf = max(0.0, 1.0 - cv)
else:
    tempo_conf = 0.0

print(f"Tempo confidence: {tempo_conf:.2f}")

analysis = {
    'tempo_bpm': tempo,
    'tempo_confidence': tempo_conf,
    'beat_times_s': beat_times.tolist()
}

preview_len = min(len(drum_stem), int(sr * 8 * 60 / tempo) + 1)
click = np.zeros(preview_len)
for t in beat_times[:8]:
    idx = int(t * sr)
    if idx < preview_len:
        click[idx:idx+200] = 0.8
preview = drum_stem[:preview_len] + click
display(Audio(preview, rate=sr))


# In[8]:


# cell 7
import numpy as np

def bar_score(beat_times, L, tol_ratio=0.25):
    bt = np.array(beat_times)
    if len(bt) < L * 2:
        return 0.0, 0
    ibi = np.median(np.diff(bt))
    bar = L * ibi
    tol = tol_ratio * ibi
    phases = (bt - bt[0]) % bar
    tick_pos = np.arange(L) * ibi
    dist = np.abs(phases[:, None] - tick_pos[None, :])
    near = (dist < tol).any(axis=1)
    matches = near.sum()
    return matches / len(bt), matches

def guess_meter(beat_times, candidates=(3, 4, 6), tol_ratio=0.25):
    scores = {}
    for L in candidates:
        score, _ = bar_score(beat_times, L, tol_ratio)
        scores[L] = score
    best_L = max(scores, key=scores.get)
    return best_L, scores[best_L], scores

bar_len, meter_conf, all_scores = guess_meter(analysis['beat_times_s'])

meter_map = {3: '3/4', 4: '4/4', 6: '6/8'}
meter = meter_map.get(bar_len, '4/4')

if meter_conf < 0.50:
    print(f"Low confidence ({meter_conf:.2f}) → fallback to 4/4")
    meter, meter_conf = '4/4', 0.0

print("Scores 3/4, 4/4, 6/8 =", [f"{all_scores[L]:.2f}" for L in (3, 4, 6)])
print(f"Chosen metre: {meter}  |  confidence = {meter_conf:.2f}")

analysis.update({
    'meter': meter,
    'meter_confidence': meter_conf
})

SLOTS_PER_BAR = BAR_GRIDS[meter]
print(f"Slots per bar = {SLOTS_PER_BAR}")


# In[9]:


# cell 8
N_FFT = 2048
N_MELS = 128
K_NEIGHBORS = 7
REC_WIDTH = 3
SMOOTH_MEDFILT = 9
PEAK_PROM_REL = 0.05
PEAK_DIST_SEC = 4.0

S = librosa.feature.melspectrogram(
    y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
    n_mels=N_MELS, power=2.0)
S_db = librosa.power_to_db(S, ref=np.max)
S_db = librosa.util.normalize(S_db, axis=0)

R = librosa.segment.recurrence_matrix(
    S_db, k=K_NEIGHBORS, width=REC_WIDTH,
    metric='cosine', mode='affinity')

R = librosa.segment.path_enhance(R, n=3)

def _checkerboard_kernel(L=8):
    k = np.ones((L, L))
    half = L // 2
    k[:half, :half] = -1
    k[half:, half:] = -1
    k -= k.mean()
    return k

kernel = _checkerboard_kernel(8)
nov_raw = ss.convolve2d(R, kernel, mode='valid').diagonal()
nov = librosa.util.normalize(nov_raw)
nov = ss.medfilt(nov, SMOOTH_MEDFILT)

min_prom = PEAK_PROM_REL * nov.max()
min_dist = int(np.round(PEAK_DIST_SEC * sr / HOP_LENGTH))
peaks, _ = ss.find_peaks(nov, prominence=min_prom, distance=min_dist)

section_frames = np.concatenate(([0], peaks))
section_times = librosa.frames_to_time(
    section_frames, sr=sr, hop_length=HOP_LENGTH)

analysis['sections'] = section_times.round(3).tolist()

print(f"Detected {len(section_times)-1} internal section boundaries at (s):",
      np.round(section_times[1:], 2))


# In[10]:


# cell 9
beat_times = np.asarray(analysis['beat_times_s'])
section_st = np.asarray(analysis['sections'])
y_len_sec = len(y) / sr

beat_end = np.concatenate((beat_times[1:], [y_len_sec]))

beat_rms = []
for t0, t1 in zip(beat_times, beat_end):
    s0 = int(round(t0 * sr))
    s1 = int(round(t1 * sr))
    if s1 <= s0:
        s1 = s0 + 1
    seg = y[s0:s1]
    beat_rms.append(float(np.sqrt(np.mean(seg**2))))
beat_rms = np.asarray(beat_rms)

section_end = np.concatenate((section_st[1:], [y_len_sec]))
sec_rms = []
for s0, s1 in zip(section_st, section_end):
    idx = np.where((beat_times >= s0) & (beat_times < s1))[0]
    if len(idx) == 0:
        sec_rms.append(0.0)
    else:
        sec_rms.append(float(np.mean(beat_rms[idx])))
sec_rms = np.asarray(sec_rms)

if sec_rms.max() > 0:
    sec_busy = (sec_rms - sec_rms.min()) / (sec_rms.max() - sec_rms.min())
else:
    sec_busy = np.zeros_like(sec_rms)

analysis.update({
    'beat_rms': beat_rms.round(6).tolist(),
    'section_energy': sec_rms.round(6).tolist(),
    'section_busyness': sec_busy.round(3).tolist()
})

print(f"Per-section RMS (dBFS proxy)  : {np.round(sec_rms, 4)}")
print(f"Normalised busyness (0-1)     : {np.round(sec_busy, 3)}")


# In[11]:


# cell 10
GROOVE_DIR = Path.home() / "Desktop" / "e-gmd-v1.0.0"
if not GROOVE_DIR.exists():
    raise FileNotFoundError(f"GROOVE_DIR not found: {GROOVE_DIR}")

ALPHA = 0.1
MARKOV_PATH = Path(f"markov_tables_o{MARKOV_ORDER}_alpha{ALPHA}.npz")

def build_markov(groove_dir: Path, order: int = MARKOV_ORDER, alpha: float = 0.1):
    shape = (2,) * (order + 1)
    tables = {m: {v: np.full(shape, alpha, dtype=float) for v in VOICES}
              for m in BAR_GRIDS}

    NOTE2VOICE = {
        36: 'kick', 35: 'kick', 38: 'snare', 40: 'snare',
        42: 'hat', 44: 'hat', 46: 'hat',
        49: 'cymbal', 57: 'cymbal',
        45: 'tom', 47: 'tom', 41: 'tom', 43: 'tom', 50: 'tom',
    }

    def process_bar(evt_list, ticks_per_slot, slots, tbl_meter):
        grids = {v: np.zeros(slots, dtype=int) for v in VOICES}
        for tick, note in evt_list:
            v = NOTE2VOICE.get(note)
            if v:
                slot = int(round(tick / ticks_per_slot)) % slots
                grids[v][slot] = 1
        for v, g in grids.items():
            T = tbl_meter[v]
            for i in range(order, slots):
                idx_prev = tuple(g[i - j - 1] for j in reversed(range(order)))
                idx = idx_prev + (g[i],)
                T[idx] += 1

    midi_files = (list(groove_dir.rglob("*.mid")) + list(groove_dir.rglob("*.MID")) +
                  list(groove_dir.rglob("*.midi")) + list(groove_dir.rglob("*.MIDI")))
    if not midi_files:
        raise FileNotFoundError(f"No MIDI files found under {groove_dir}")

    for mf_path in tqdm(midi_files, desc=f"Building {order}-gram tables"):
        mf = MidiFile(mf_path)
        tpq = mf.ticks_per_beat
        meter = "4/4"
        for tr in mf.tracks:
            for msg in tr:
                if msg.type == "time_signature":
                    cand = f"{msg.numerator}/{msg.denominator}"
                    if cand in BAR_GRIDS:
                        meter = cand
                    break
        slots = BAR_GRIDS[meter]
        bar_ticks = tpq * 4
        ticks_per_slot = bar_ticks / slots
        cur = []
        acc = 0
        for msg in mf:
            acc += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                cur.append((acc % bar_ticks, msg.note))
            if acc >= bar_ticks:
                process_bar(cur, ticks_per_slot, slots, tables[meter])
                cur.clear()
                acc -= bar_ticks
        if cur:
            process_bar(cur, ticks_per_slot, slots, tables[meter])
    return tables

if MARKOV_PATH.exists():
    print(f"[Markov] loading cached order-{MARKOV_ORDER} tables …")
    markov_tables = np.load(MARKOV_PATH, allow_pickle=True)["tables"].item()
else:
    print(f"[Markov] cache not found → building order-{MARKOV_ORDER} tables …")
    markov_tables = build_markov(GROOVE_DIR, order=MARKOV_ORDER, alpha=ALPHA)
    np.savez_compressed(MARKOV_PATH, tables=markov_tables)
    print(f"[Markov] tables saved → {MARKOV_PATH.resolve()}")

for m in BAR_GRIDS:
    for v in ('kick', 'snare', 'hat'):
        print(f"{m:<3} | {v:<6} total = {markov_tables[m][v].sum():.0f}")
print("--------------------------------")
for meter in BAR_GRIDS:
    for v in VOICES:
        total = markov_tables[meter][v].sum()
        print(f"{meter:<3} | {v:<6} = {total:>8.0f}")


# In[12]:


# cell 11
METER_TO_BPB = {'4/4': 4, '3/4': 3, '6/8': 6}
bpb = METER_TO_BPB[analysis['meter']]

beat_times = np.asarray(analysis['beat_times_s'])
n_beats = len(beat_times)

bars_exact = n_beats / bpb
n_bars = int(np.ceil(bars_exact))

bar_starts = beat_times[::bpb]
if len(bar_starts) < n_bars:
    bar_starts = np.append(bar_starts, beat_times[-1])

analysis.update({
    'beats_per_bar': bpb,
    'total_beats': int(n_beats),
    'total_bars': int(n_bars),
    'bar_start_times_s': bar_starts.round(3).tolist()
})

print(f"Total beats    : {n_beats}")
print(f"Beats per bar : {bpb}")
print(f"Song length    : {n_bars} bars  (exact = {bars_exact:.2f})")


# In[13]:


# cell 12
def sample_markov(table, n_slots, rng, prob_floor=0.03):
    out = np.zeros(n_slots, dtype=int)
    unigram = table.sum(axis=(0, 1, 2))
    p_uni = unigram / unigram.sum()
    p_uni = np.clip(p_uni, prob_floor, None)
    p_uni /= p_uni.sum()
    for i in range(3):
        out[i] = rng.choice([0, 1], p=p_uni)
    for i in range(3, n_slots):
        ctx = table[out[i - 3], out[i - 2], out[i - 1]]
        if ctx.sum() == 0:
            ctx = table[:, out[i - 2], out[i - 1], :].sum(axis=0)
            if ctx.sum() == 0:
                ctx = unigram
        probs = ctx / ctx.sum()
        probs = np.clip(probs, prob_floor, None)
        probs /= probs.sum()
        out[i] = rng.choice([0, 1], p=probs)
    return out

rng = np.random.default_rng(42)
meter = analysis['meter']
beats_per_bar = analysis['beats_per_bar']
slots_per_bar = SLOTS_PER_BAR
n_bars = analysis['total_bars']
total_slots = n_bars * slots_per_bar
FLOORS = dict(kick=0.05, snare=0.04, hat=0.02, cymbal=0.01, tom=0.02)
slot_grids = {v: np.zeros(total_slots, dtype=int) for v in VOICES}
for v in VOICES:
    table = markov_tables[meter][v]
    floor = FLOORS.get(v, 0.03)
    for bar_idx in range(n_bars):
        bar = sample_markov(table, slots_per_bar, rng, prob_floor=floor)
        if v in ('kick', 'hat'):
            bar[0] = 1
        if v == 'hat' and slots_per_bar >= 32:
            for s in (8, 16, 24):
                bar[s] = 1
        if v == 'snare' and beats_per_bar == 4:
            bar[slots_per_bar // 2] = 1
        if v == 'kick' and bar_idx == 0:
            bar[0] = 1
        start = bar_idx * slots_per_bar
        slot_grids[v][start:start + slots_per_bar] = bar
slot_grids['kick'][0] = 1
analysis['slot_grids'] = {v: g.tolist() for v, g in slot_grids.items()}
for v in VOICES:
    print(f"{v:<6}: {slot_grids[v].sum():>4} hits over {n_bars} bars")


# In[14]:


# cell 13
tempo_bpm = analysis['tempo_bpm']
beats_per_bar = analysis['beats_per_bar']
slots_per_bar = SLOTS_PER_BAR
slot_dur_sec = 60.0 / tempo_bpm * beats_per_bar / slots_per_bar
slot_ms = int(round(slot_dur_sec * 1000))

print(f"Slot duration = {slot_dur_sec*1000:.2f} ms")

events = []
for v in VOICES:
    grid = np.asarray(analysis['slot_grids'][v])
    on = np.nonzero(grid)[0]
    for idx in on:
        events.append((idx * slot_ms, v))

events.sort(key=lambda t: t[0])

analysis['events'] = [(int(t), v) for t, v in events]
analysis['slot_ms'] = slot_ms

print(f"Total queued hits: {len(events)}")
for v in VOICES:
    hits = sum(ev[1] == v for ev in events)
    print(f"{v:<6}: {hits:>4} hits")


# In[15]:


# cell 14
try:
    USER_PAN
except NameError:
    USER_PAN = dict(kick=4, snare=4, hat=3, cymbal=5, tom=2)

def step_to_pan(step: int) -> float:
    return (step - 4) / 3.0

events = analysis['events']
slot_ms = analysis['slot_ms']

last_ms = events[-1][0] if events else 0
tail_pad_ms = 4000
total_ms = last_ms + slot_ms + tail_pad_ms
drum_bus = AudioSegment.silent(duration=total_ms, frame_rate=sr)

rng = np.random.default_rng(43)

for start_ms, voice in events:
    hit = render_hit(voice)
    hit = hit.apply_gain(rng.uniform(-3.0, 0.0))
    hit = hit.pan(step_to_pan(USER_PAN.get(voice, 4)))
    drum_bus = drum_bus.overlay(hit, position=start_ms)

drum_bus = drum_bus.apply_gain(-1 - drum_bus.max_dBFS)
analysis['drum_bus_length_ms'] = len(drum_bus)

print(f"Drum bus rendered: {len(drum_bus)/1000:.2f} s  |  "
      f"peak {drum_bus.max_dBFS:+.2f} dBFS  |  total hits = {len(events)}")

preview_ms = min(len(drum_bus), 5000)
buf = BytesIO()
drum_bus[:preview_ms].export(buf, format="wav")
buf.seek(0)
display(Audio(buf.read(), rate=sr))


# In[16]:


# cell 15
drum_bus = drum_bus.apply_gain(-1 - drum_bus.max_dBFS)
export_path = OUTPUT_DIR / f"{AUDIO_PATH.stem}_generated_drums.wav"
drum_bus.export(export_path, format="wav")
print(f"[Export] Drum track written → {export_path.resolve()}")
print(f"Length  : {len(drum_bus)/1000:.2f} s  |  peak {drum_bus.max_dBFS:+.2f} dBFS")


# In[17]:


# cell 16
preview_ms = min(len(drum_bus), 100_000)
buf = BytesIO()
drum_bus[:preview_ms].export(buf, format="wav")
buf.seek(0)
display(Audio(buf.read(), rate=sr))


# In[ ]:




