"""P1, 8 tile-aligned fixed heads per block: heads 0-7 (Q ciphertexts 0-3) attend with a public pattern.

Cerium's attention runs QK^T and softmax per 4 query heads (2 Q ciphertexts) and AV per 8 heads (4 softmax
ciphertexts with one V ciphertext). Fixing heads 0-7 drops 2 of the 8 QK^T calls and 2 of the 8 softmax calls,
and replaces the first AV call by `p1_public_av`: the same BSGS diagonal extraction of V, but the score side is
a public matrix already rotated and masked (512 plaintext vectors), so each product is pt x ct, not ct x ct.
Outputs keep AV's scale and level (scale 84, one level below the diagonals). The public matrix values are
placeholders (with_defaults.py); timing is data-oblivious. The Q projection still produces all 32 heads.
The runner sets functions up by name: patches/p1-runner.patch adds p1_public_av when it is compiled.
"""


def install(LC):
    S = LC.SCALE

    def p1_function():
        function = LC.CeriumFunction("p1_public_av", 1, 0)
        with function:
            ct2 = LC.CiphertextArgument("B", 3 * S, 10)
            baby = [i * 256 for i in range(8)]
            giant = [i * 256 * 8 for i in range(16)]
            pts = [LC.PeriodicPlaintextInput(f"mask_128x128_rot_{i * 128}", S + S // 2, ct2.level(), 128)
                   for i in range(128)]
            diag = LC.BsgsMultiplyAccumulate(ct2, pts, baby, giant, rescaleLevels=1)
            diag_vec = LC.MakeVector(LC.HoistedRotate(diag, [256 * bs for bs in range(8)])).doubleRescale()
            for n in range(4):
                acc = []
                for gs in range(16):
                    p = LC.MakeVector([LC.PlaintextInput(f"p1_av_{n}_{gs}_{bs}", 2 * S + S // 2, diag_vec.level())
                                       for bs in range(8)])
                    parts = LC.BreakVector(p * diag_vec)
                    total = parts[0]
                    for bs in range(1, 8):
                        total += parts[bs]
                    acc.append(total)
                out = LC.RotateAccumulateMany(acc, [256 * 8 * gs for gs in range(16)]).rescale()
                LC.FunctionOutput(f"sumi{n}", out)
        LC.__dict__["__p1_public_av_function__"] = function

    original_av_definer = LC.matmul_ct128x128_ct128x128_function

    def av_definers():
        original_av_definer()
        p1_function()

    def attention(x, prefix, block, testOutputPredicate):
        Q, K, Vv = LC.attention_matmul_qkv(x, block)
        QK = [None] * 16
        for i in range(4, 16, 2):                      # QK^T only for heads 8-31
            QK0, QK1 = LC.matmul_ct128x128_ct128x128_transpose((Q[i], Q[i + 1]), K[i // 4], f"attention_{i}")
            QK[i] = QK0.modswitch().modswitch()
            QK[i + 1] = QK1.modswitch().modswitch()
        softmax = [None] * 16
        for i in range(4, 16, 2):
            softmax[i], softmax[i + 1] = LC.softmax_128x128_vec(QK[i], QK[i + 1], f"attention_{i}")
        att = [None] * 16
        out = LC.CeriumFunctionCall(LC.__dict__["__p1_public_av_function__"], {"B": Vv[0]})
        att[0:4] = [out[f"sumi{n}"] for n in range(4)]
        for i in range(4, 16, 4):
            att[i:i + 4] = LC.matmul_ct128x128_ct128x128(softmax[i:i + 4], Vv[i // 4], f"attention_{i}")
        return LC.attention_matmul_o(att, block)

    LC.matmul_ct128x128_ct128x128_function = av_definers
    LC.attention = attention
