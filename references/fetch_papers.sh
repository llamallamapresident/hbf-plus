#!/usr/bin/env bash
# Download the papers listed in references/README.md into references/papers/.
# The IEEE CAL letters (lca26-*.pdf) are paywalled; add them by hand.
set -euo pipefail
cd "$(dirname "$0")" && mkdir -p papers && cd papers
for id in 2608.11668 2503.08415 2609.39131 2610.23503 2609.09800 2611.11036 2407.00079 2506.02634 \
          2309.06180 2312.07104 2510.09665 2412.19437 2505.09343 2409.14317 2608.00101 2505.09999 \
          2606.30560 2510.05497 2607.10186 2609.23816 2609.18675 2608.25062 2608.13868 2603.01175 \
          2610.08378 2609.07175 2609.28870 2608.13057 2611.06057 2402.07033 \
          2609.29246 2611.19861 2609.25782 2611.22746 2611.14776 2608.14333 2609.15636 2608.13127 \
          2610.22863 2611.10178 2610.30791 2610.31169 2609.33762 2501.02517 1805.03283 1807.05140 \
          2501.09605 2511.03944; do
  [ -s "arxiv-$id.pdf" ] || { curl -sSL -o "arxiv-$id.pdf" "https://arxiv.org/pdf/$id"; sleep 3; }
done
[ -s sosp23-s3fifo.pdf ] || curl -sSL -o sosp23-s3fifo.pdf https://jasony.me/publication/sosp23-s3fifo.pdf
[ -s fast03-arc-megiddo.pdf ] || curl -sSL -o fast03-arc-megiddo.pdf https://www.usenix.org/legacy/events/fast03/tech/full_papers/megiddo/megiddo.pdf
[ -s hotinfra26-micron-hbf.pdf ] || curl -sSL -o hotinfra26-micron-hbf.pdf https://hotinfra.org/2026/papers/hotinfra26-final83.pdf
[ -s ocp-hbf-spec-v0.7.0.pdf ] || curl -sSL -o ocp-hbf-spec-v0.7.0.pdf https://www.opencompute.org/documents/ocp-hbf-architecture-specification-v0-7-0-final-pdf
[ -s zenodo-freeinference-sessions.pdf ] || curl -sSL -o zenodo-freeinference-sessions.pdf "https://zenodo.org/records/23903440/files/view.pdf?download=1"
ls -1 | wc -l
