#!/bin/bash
#
# Prepares Penn Treebank for main_LM.py, and LibriSpeech for main_En_De.py and main_CTC.py (below), and
# writes the configs they run with. Run from the project root ($PYTHON may name the interpreter to use).
#
# Input: Mikolov's simple-examples.tgz (the Penn Treebank text main_LM.py's configs/ptb_lm.yaml names)
# in $PTB_DIR.
# Outputs, all under $PTB_DIR except exps/ (in this project's .gitignore):
#   simple-examples/data/ptb.{train,valid,test}.txt   extracted from the archive
#   vocab.txt        <pad> (index 0, the padding main_LM.py masks), then every word of ptb.train.txt,
#                    most frequent first
#   ptb_lm.yaml      configs/ptb_lm.yaml with its data and vocabulary paths pointing at the above, and
#                    the keys utils/arguments.py reads that it lacks: dirs.exp, the train and dev
#                    tfdata directories (under $PTB_DIR/tfdata, unused by main_LM.py) and
#                    model.D.max_label_len (its max_seq_len, 400). num_steps bounds the run to 100
#                    steps (shipped: 500000, which main_LM.py did not read).
#   exps/            the directory utils/arguments.py creates its experiment directory in
# Idempotent: an extracted file, the vocabulary and the config are kept and not redone.

set -euo pipefail

PYTHON="${PYTHON:-python3.10}"
PTB_DIR="${PTB_DIR:-$HOME/.cache/python-subjects/assets/ptb}"
DATA="$PTB_DIR/simple-examples/data"

for split in train valid test; do
	[[ -s $DATA/ptb.$split.txt ]] || tar -xzf "$PTB_DIR/simple-examples.tgz" -C "$PTB_DIR" "./simple-examples/data/ptb.$split.txt"
done

if [[ ! -s $PTB_DIR/vocab.txt ]]; then
	"$PYTHON" - "$DATA/ptb.train.txt" "$PTB_DIR/vocab.txt.tmp" <<'PY'
import collections, sys
counts = collections.Counter()
for line in open(sys.argv[1]):
    counts.update(line.split())
with open(sys.argv[2], "w") as f:
    f.write("<pad>\n")
    for word, _ in counts.most_common():
        f.write(word + "\n")
PY
	mv "$PTB_DIR/vocab.txt.tmp" "$PTB_DIR/vocab.txt"
fi

if [[ ! -s $PTB_DIR/ptb_lm.yaml ]]; then
	sed -e "s#/data/sxu/easton/data/PTB/train#$DATA/ptb.train.txt\n        tfdata: $PTB_DIR/tfdata/train#" \
		-e "s#/data/sxu/easton/data/PTB/valid#$DATA/ptb.valid.txt\n        tfdata: $PTB_DIR/tfdata/dev#" \
		-e "s#/data/sxu/easton/data/PTB/test#$DATA/ptb.test.txt#" \
		-e "s#/data/sxu/easton/data/PTB/vocab_2k.txt#$PTB_DIR/vocab.txt#" \
		-e "s#^    type: csv#    type: csv\n    exp: ptb#" \
		-e "s#^    structure: lstm#    D:\n        max_label_len: 400\n    structure: lstm#" \
		-e "s#^num_steps: 500000#num_steps: 100#" \
		configs/ptb_lm.yaml > "$PTB_DIR/ptb_lm.yaml.tmp"
	mv "$PTB_DIR/ptb_lm.yaml.tmp" "$PTB_DIR/ptb_lm.yaml"
fi

mkdir -p exps

# main_En_De.py and main_CTC.py run on LibriSpeech dev-clean (training) and test-clean (evaluation), from
# the librispeech asset in $LIBRI_DIR, when it is placed (main_LM.py's runs do not have it):
# libri_ctc_prep.py writes their features, subword transcripts, wav lists, TFRecords and bounded
# configs under $LIBRI_DIR/uasr (see its docstring).
LIBRI_DIR="${LIBRI_DIR:-$HOME/.cache/python-subjects/assets/librispeech}"
if [[ -s $LIBRI_DIR/dev-clean.tar.gz && -s $LIBRI_DIR/test-clean.tar.gz ]]; then
	for split in dev-clean test-clean; do
		[[ -d $LIBRI_DIR/LibriSpeech/$split ]] || tar -xzf "$LIBRI_DIR/$split.tar.gz" -C "$LIBRI_DIR"
	done
	u=$LIBRI_DIR/uasr
	[[ -s $u/tfdata/test-clean/tfdata.info && -s $u/tfdata/dev-clean-300/tfdata.info && -s $u/tfdata/dev-clean-rest/tfdata.info && -s $u/libri_clm.yaml && -s $u/libri_en_de.yaml && -s $u/libri_ctc.yaml ]] && grep -qx "num_steps: 300" $u/libri_ctc.yaml \
		|| "$PYTHON" libri_ctc_prep.py "$LIBRI_DIR"
fi
