"""Prepares LibriSpeech for main_En_De.py and main_CTC.py, from the corpus's librispeech asset, and
writes the configs they run with. Run by setup.sh, from the project root, as <python> libri_ctc_prep.py
<librispeech dir> (the dir holding LibriSpeech/). Outputs, all under <librispeech dir>/uasr:
  feats.<set>.ark/.scp   13 MFCCs per 10 ms frame, mean/std normalized as utils' audio2vector computes
                         them, for dev-clean (training) and test-clean (evaluation), as Kaldi ark/scp
  <set>.trans, subword.vocab, bpe.model   a 1,000-piece BPE model trained on dev-clean's text, each
                         utterance as its pieces, and the vocabulary with <pad>, <sos>, <eos> first
  <set>.wav.scp          utterance id and flac path, which main_CTC.py's dataset reads
  libri_en_de.yaml, libri_ctc.yaml   configs/libri/libri_resconv_gru.yaml and
                         configs/aishell/aishell_CTC.yaml with these paths, unspliced 13-dim features
                         (contexts 0, downsample 1, no deltas), subword units, evaluation, decoding and a
                         checkpoint every 50 steps, and num_steps 100 (shipped: never stops).
                         libri_ctc.yaml also halves num_batch_tokens to 10000: its unspliced frames
                         are longer than the shipped config's 3x-downsampled ones, and at 20000
                         main_CTC.py ran the GPU out of memory
  tfdata/<set>           TFRecords from the subject's own TFData.split_save
Idempotent: an existing output is kept.
"""
import glob, os, re, sys
import numpy as np, soundfile, kaldiio, sentencepiece as spm
from python_speech_features import mfcc

L = os.path.join(sys.argv[1], "LibriSpeech")
D = os.path.join(sys.argv[1], "uasr"); os.makedirs(D, exist_ok=True)
VOCAB = 1000


def utts(split):
    for t in sorted(glob.glob(f"{L}/{split}/*/*/*.trans.txt")):
        d = os.path.dirname(t)
        for line in open(t):
            u, text = line.strip().split(" ", 1)
            yield u, f"{d}/{u}.flac", text


if not os.path.exists(f"{D}/bpe.model"):
    with open(f"{D}/text.txt", "w") as f:
        for _, _, text in utts("dev-clean"):
            f.write(text.lower() + "\n")
    spm.SentencePieceTrainer.train(input=f"{D}/text.txt", model_prefix=f"{D}/bpe", vocab_size=VOCAB,
                                   model_type="bpe", character_coverage=1.0)
sp = spm.SentencePieceProcessor(model_file=f"{D}/bpe.model")
if not os.path.exists(f"{D}/subword.vocab"):
    with open(f"{D}/subword.vocab", "w") as f:
        for t in ["<pad>", "<sos>", "<eos>"] + [sp.id_to_piece(i) for i in range(sp.get_piece_size())]:
            f.write(t + "\n")
for split in ("dev-clean", "test-clean"):
    scp = f"{D}/feats.{split}.scp"
    if not os.path.exists(scp):
        with kaldiio.WriteHelper(f"ark,scp:{D}/feats.{split}.ark,{scp}.tmp") as w, open(f"{D}/{split}.trans", "w") as tr:
            for u, flac, text in utts(split):
                sig, rate = soundfile.read(flac, dtype="int16")
                x = mfcc(sig, samplerate=rate, numcep=13).astype(np.float32)
                w(u, (x - np.mean(x)) / np.std(x))
                tr.write(u + " " + " ".join(sp.encode(text.lower(), out_type=str)) + "\n")
        os.replace(f"{scp}.tmp", scp)
    if not os.path.exists(f"{D}/{split}.wav.scp"):
        with open(f"{D}/{split}.wav.scp", "w") as f:
            for u, flac, _ in utts(split):
                f.write(f"{u} {flac}\n")

# main_CTC.py trains on a SUBSET of dev-clean, its first SUBSET utterances in sorted order: it calls
# get_logits_len on every training batch, so on all 2,703 utterances new batch shapes kept appearing for
# over 1,200 steps, and no short bound kept its trace count; on a subset they recur within an epoch.
SUBSET = 300
# Its bound: get_logits_len's no-signature trace count on the subset was 162, 169 and 175 at 100, 300 and
# 600 steps (the extra shapes are leftover batches, which vary with each epoch's shuffle), so a longer
# run can add a few more; 300 steps is within 4% of 600.
CTC_STEPS = 300
sub = f"dev-clean-{SUBSET}"
for kind in ("feats.{}.scp", "{}.trans", "{}.wav.scp"):
    out = f"{D}/{kind.format(sub)}"
    if not os.path.exists(out):
        lines = open(f"{D}/{kind.format('dev-clean')}").readlines()[:SUBSET]
        open(out + ".tmp", "w").writelines(lines)
        os.replace(out + ".tmp", out)

# main_CLM.py's unlabelled audio ("untrain") and its discriminator's text: the dev-clean utterances
# outside the subset, the text being their transcripts in the same subword units, without utterance ids.
unl = "dev-clean-rest"
for kind in ("feats.{}.scp", "{}.trans"):
    out = f"{D}/{kind.format(unl)}"
    if not os.path.exists(out):
        lines = open(f"{D}/{kind.format('dev-clean')}").readlines()[SUBSET:]
        open(out + ".tmp", "w").writelines(lines)
        os.replace(out + ".tmp", out)
lm_text = f"{D}/{unl}.txt"
if not os.path.exists(lm_text):
    open(lm_text + ".tmp", "w").writelines(l.split(" ", 1)[1] for l in open(f"{D}/{unl}.trans"))
    os.replace(lm_text + ".tmp", lm_text)

steps = "dev_step: 50\ndecode_step: 50\nsave_step: 50\nnum_steps: 100\n"
en_de = f"{D}/libri_en_de.yaml"
if not os.path.exists(en_de):
    t = open("configs/libri/libri_resconv_gru.yaml").read()
    paths = {"train": "dev-clean", "dev": "test-clean", "test": "test-clean"}
    for part, split in paths.items():
        t = re.sub(rf"(\n    {part}:\n        scp: ).*", rf"\g<1>{D}/feats.{split}.scp", t)
        t = re.sub(rf"(\n    {part}:\n        scp: .*\n        trans: ).*", rf"\g<1>{D}/{split}.trans", t)
        t = re.sub(rf"(\n    {part}:\n        scp: .*\n        trans: .*\n        tfdata: ).*", rf"\g<1>{D}/tfdata/{split}", t)
    t = re.sub(r"(\n    vocab: ).*", rf"\g<1>{D}/subword.vocab", t)
    t = t.replace("dev_step: 600\ndecode_step: 600\nsave_step: 600\n", steps)
    assert "/mnt/" not in t.split("# checkpoint")[0] and "num_steps: 100" in t
    open(en_de, "w").write(t)
ctc = f"{D}/libri_ctc.yaml"
if not os.path.exists(ctc) or f"\nnum_steps: {CTC_STEPS}\n" not in open(ctc).read():
    rest = "data:" + open("configs/aishell/aishell_CTC.yaml").read().split("\ndata:", 1)[1]
    for a, b in [("left_context: 3", "left_context: 0"), ("right_context: 3", "right_context: 0"),
                 ("downsample: 2", "downsample: 1"), ("add_delta: True", "add_delta: False"),
                 ("unit: phone", "unit: subword"),
                 ("dev_step: 200\ndecode_step: 200\nsave_step: 200\n", steps.replace("num_steps: 100", f"num_steps: {CTC_STEPS}")),
                 ("num_batch_tokens: 20000", "num_batch_tokens: 10000")]:
        assert a in rest, a
        rest = rest.replace(a, b)
    dirs = "".join([
        "dirs:\n    exp: libri\n",
        f"    train:\n        trans: {D}/{sub}.trans\n        wav_scp: {D}/{sub}.wav.scp\n        tfdata: {D}/tfdata/{sub}\n",
        f"    dev:\n        trans: {D}/test-clean.trans\n        wav_scp: {D}/test-clean.wav.scp\n        tfdata: {D}/tfdata/test-clean\n",
        f"    test:\n        trans: {D}/test-clean.trans\n    type: csv\n    vocab: {D}/subword.vocab\n\n"])
    open(ctc, "w").write(dirs + rest)

clm = f"{D}/libri_clm.yaml"
if not os.path.exists(clm):
    t = open("configs/libri/libri_resconv_gru_clm.yaml").read()
    paths = {"train": sub, "dev": "test-clean", "test": "test-clean"}
    for part, split in paths.items():
        t = re.sub(rf"(\n    {part}:\n        scp: ).*", rf"\g<1>{D}/feats.{split}.scp", t)
        t = re.sub(rf"(\n    {part}:\n        scp: .*\n        trans: ).*", rf"\g<1>{D}/{split}.trans", t)
        t = re.sub(rf"(\n    {part}:\n        scp: .*\n        trans: .*\n        tfdata: ).*", rf"\g<1>{D}/tfdata/{split}", t)
    t = re.sub(r"(\n    untrain:\n        scp: ).*", rf"\g<1>{D}/feats.{unl}.scp", t)
    t = re.sub(r"(\n    untrain:\n        scp: .*\n        tfdata: ).*", rf"\g<1>{D}/tfdata/{unl}", t)
    t = re.sub(r"(\n    lm:\n        data: ).*", rf"\g<1>{lm_text}", t)
    t = re.sub(r"(\n    vocab: ).*", rf"\g<1>{D}/subword.vocab", t)
    t = re.sub(r"\n    checkpoint_G: .*", "", t)   # no pretrained generator: train it from scratch
    t = t.replace("dev_step: 600\ndecode_step: 600\nsave_step: 600\n", steps)
    assert "/mnt/" not in t and "num_steps: 100" in t
    open(clm, "w").write(t)

sys.argv = [sys.argv[0], en_de]   # utils.arguments reads the config from sys.argv[-1]
sys.path.insert(0, os.getcwd())
from utils.arguments import args
from utils.dataset import ASR_align_ArkDataSet
from utils.tools import TFData
from utils.arguments import AttrDict
subset_part = AttrDict(scp=f"{D}/feats.{sub}.scp", trans=f"{D}/{sub}.trans", tfdata=args.dirs.train.tfdata.parent / sub)
rest_part = AttrDict(scp=f"{D}/feats.{unl}.scp", trans=None, tfdata=args.dirs.train.tfdata.parent / unl)
for part in (args.dirs.train, args.dirs.dev, subset_part, rest_part):
    if (part.tfdata / "tfdata.info").exists():
        continue
    part.tfdata.mkdir(parents=True, exist_ok=True)   # split_save writes into it, and does not create it
    ds = ASR_align_ArkDataSet(scp_file=part.scp, trans_file=part.trans, align_file=None, feat_len_file=None,
                              args=args, _shuffle=False, transform=False)
    TFData(dataset=ds, dir_save=part.tfdata, args=args).split_save()
