# Profiler-Feedback Kernels

Reproducibility repository for the paper "Does Profiler Feedback Make LLM-Written Kernels Faster? Seeded Tests from 4B to 30B" (submitted to iWAPT 2027, held with IPDPS 2027). Code, measurement scripts and per-experiment results are below, one folder per experiment, numbered as in the paper.

Vizuara AI Labs.

## Experiments

One folder per experiment, numbered as in the paper. Each holds the code and measurement scripts that produced its numbers, the decision rule hashed before the run, the summary files behind the tables and figures, and a README that says which numbers they back. Our internal numbering differs at the end: the room check before the compute-bound run was internal Exp05, so the paper's Exp05 is internal Exp06, with the room check in its subfolder.

| Paper | Folder | Internal | Backs |
|-|-|-|-|
| Exp01 | exp01-blank-start | exp01 | Setup controls, Section III |
| Exp02 | exp02-pivot-30b | exp02-pivot | Section III, task screen |
| Exp03 | exp03-seeded-ladder | exp03-seeded-ladder | Section III |
| Exp04 | exp04-more-seeds | exp04-more-seeds | Table I, Fig. 2 |
| Exp05 | exp05-compute-bound (folder to follow) | exp06-compute-bound, exp05-room-check | Tables II to IV, Fig. 3, Appendix B |

The per-candidate records (every prompt, reply, kernel and verdict) are not included. The Tesla T4 measurements of Appendix A were made separately and are not reproduced here.
