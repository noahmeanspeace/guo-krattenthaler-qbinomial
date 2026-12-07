# Full Coefficient Signs of a Gaussian Binomial Double Quotient

Exact integer, Durfee-square/boundary, and `2^{-128}` fixed-point rational verification scripts and certificates accompanying the manuscript:

> **Full Coefficient Signs of a Gaussian Binomial Double Quotient**  
> Xuhao Yang  
> College of Physics, Sichuan University, Chengdu, China  
> ORCID: [0009-0004-8783-9788](https://orcid.org/0009-0004-8783-9788) · Email: `noahmeanspeace@gmail.com`

## Repository Structure

- `2026-11-28_q-guo-krattenthaler-2013-conjecture-7/outputs/certificates/` — Primary exact verification scripts and certificates:
  - `verify.py` — Exact baseline check for Guo–Krattenthaler Conjecture 7.4.
  - `family_check.py` — Exact polynomial family check for `m = 5` and all admissible `9 <= m <= 304`.
  - `boundary_check.py` — Exact integer/rational Durfee-square and box-truncation checks.
  - `exact_cells.py` — Exact `2^{-128}` fixed-point rational cell enclosure verifier over all 512 tilt cells.
  - `uniform.py`, `hook-referee-check.py`, `referee-global-check.py`, and precomputed JSON/JSONL/CSV certificates.
- `2026-11-28_q-guo-krattenthaler-2013-conjecture-7/work/` — Supporting derivation and referee cross-check scripts.

## Setup

Core exact arithmetic scripts (`verify.py`, `family_check.py`, `boundary_check.py`, `exact_cells.py`) require **Python 3.9+** (standard library only). For `uniform.py`, install `numpy`:

```bash
python -m pip install -r requirements.txt
```

## Verification Commands

Run from `2026-11-28_q-guo-krattenthaler-2013-conjecture-7/outputs/certificates/`:

```bash
python boundary_check.py
python exact_cells.py
python family_check.py
```

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{yang2026guokrattenthalerqbinomial,
  title   = {Full Coefficient Signs of a Gaussian Binomial Double Quotient},
  author  = {Yang, Xuhao},
  journal = {Journal of Combinatorial Theory, Series A},
  year    = {2026}
}
```
