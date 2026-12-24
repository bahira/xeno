# XENO-FRONTIER

Hybrid general-model research foundation for XENO.

**Status:** implementation scaffold; not a trained frontier model.

- Open-weight causal-LM backbone remains the immutable reference.
- LoRA/SFT adaptation is optional and separate from base weights.
- XENO codec, integrity receipts, XVM and SPEAR remain behind parity and quality gates.
- Custom attention and CUDA kernels are disabled until independently validated.

See `docs/XENO_FRONTIER.md` for architecture, hardware constraints and milestones. Run tests with:

```bash
PYTHONPATH=. python -m unittest discover -s tests -p 'test_xeno_frontier_spec.py' -v
```

The initial 35B-A3B checkpoint is a candidate only, not verified here and not a Tesla T4 training target.