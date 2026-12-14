"""Bilinear GLU: SiLU(v) * w -> v * w (SiLU replaced by the identity), same interface as silu_internal.

The original computes res = b1*(P*w) + b2*(Q*w) + b3*(x*w) from three sign tests (b1, b2, b3) and two
polynomials (P, Q). This keeps only the x*w path: v is still bootstrapped (it arrives at level 2, w at 8),
scaled and level-matched exactly as the original does it, and the ct*ct product with the 0/1 mask b3 becomes
a pt*ct product with the scalar silu_one, at the scale that makes the output's scale and level equal the
original's (OUT_SCALE / OUT_LEVEL, read with hooks/probe_silu.py). Values are meaningless here (synthetic
weights; silu_one's encoded scale differs); timing is data-oblivious.
"""
OUT_SCALE = 84     # 3 * SCALE, from probe_silu.py (2026-12-01)
OUT_LEVEL = 6


def install(llama_cerium):
    lc = llama_cerium

    def bilinear(v, w):
        v = lc.bootstrap(v, "b33_2", 19)
        v = v * lc.PlaintextInput("silu_vRF1", 0, v.level(), scalar=True)
        for _ in range(5):
            v = v.modswitch()
        v = (v * lc.PlaintextInput("silu_xRF2", lc.SCALE, v.level(), scalar=True)).doubleRescale()
        for _ in range(6):
            v = v.modswitch()
        vw = (w * v).relinearize().doubleRescale()
        res = vw * lc.PlaintextInput("silu_one", OUT_SCALE - vw.scale(), vw.level(), scalar=True)
        print(f"BILINEAR out scale={res.scale()} level={res.level()} (want {OUT_SCALE} {OUT_LEVEL})", flush=True)
        assert (res.scale(), res.level()) == (OUT_SCALE, OUT_LEVEL)
        return res
    lc.silu_internal = bilinear
