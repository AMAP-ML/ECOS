# ECOS: Exploration-Calibrated On-Policy Self-Distillation

Chengxiang Huang<sup>1</sup>, Haopeng Zhang<sup>1</sup>, Rui Dai<sup>1</sup>, Kaikui Liu<sup>1</sup>, Xiangxiang Chu<sup>1</sup>, and Piotr Koniusz<sup>2,3</sup>

<sup>1</sup> Amap Alibaba · <sup>2</sup> University of New South Wales · <sup>3</sup> CSIRO

[Read the paper (arXiv version, PDF)](paper/ECOS.pdf)

Reward extrapolation in on-policy self-distillation can cause a student model to generate short, nearly deterministic responses. ECOS estimates how training on each extrapolated target would change the entropy of the student's completions. It adjusts targets when the predicted drop in entropy exceeds a limit derived from the teacher.

## Code availability

We will release the implementation in this repository.
