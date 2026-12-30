#!/usr/bin/env python3
"""
Works out the input limits of the 32 bit inverse dct in src/image/jpeg.cpp (idct_1d_avx2).

Every value the 1d transform computes, products and partial sums included, is a linear combination of its 8
inputs. This follows the transform step by step, in the order the code computes it, and finds the largest
coefficient of any input in any of those values. With M that coefficient, |value| <= M * sum(|inputs|), so the
32 bit lanes can't overflow as long as M * sum(|inputs|) plus the rounding constant of the final descale stays
below 2^31. The decoder checks those sums per block and takes the 64 bit transform when they are larger.

usage: python3 scripts/idct_bound.py
"""

CONST_BITS = 13
PASS1_BITS = 2

FIX_0_298631336 = 2446
FIX_0_390180644 = 3196
FIX_0_541196100 = 4433
FIX_0_765366865 = 6270
FIX_0_899976223 = 7373
FIX_1_175875602 = 9633
FIX_1_501321110 = 12299
FIX_1_847759065 = 15137
FIX_1_961570560 = 16069
FIX_2_053119869 = 16819
FIX_2_562915447 = 20995
FIX_3_072711026 = 25172

values = []


class Linear:
    """a linear combination of the 8 inputs, every one that gets made is remembered"""

    def __init__(self, coefficients):
        self.c = list(coefficients)
        values.append(self)

    def __add__(self, other):
        return Linear(a + b for a, b in zip(self.c, other.c))

    def __sub__(self, other):
        return Linear(a - b for a, b in zip(self.c, other.c))

    def __mul__(self, k):
        return Linear(a * k for a in self.c)


def idct_1d(inputs):
    """the steps of idct_1d_avx2, same order, same grouping"""
    z2, z3 = inputs[2], inputs[6]
    z1 = (z2 + z3) * FIX_0_541196100
    even2 = z1 - z3 * FIX_1_847759065
    even3 = z1 + z2 * FIX_0_765366865
    z2, z3 = inputs[0], inputs[4]
    even0 = (z2 + z3) * (1 << CONST_BITS)
    even1 = (z2 - z3) * (1 << CONST_BITS)
    tmp10, tmp13 = even0 + even3, even0 - even3
    tmp11, tmp12 = even1 + even2, even1 - even2

    tmp0, tmp1, tmp2, tmp3 = inputs[7], inputs[5], inputs[3], inputs[1]
    z1, z2, z3, z4 = tmp0 + tmp3, tmp1 + tmp2, tmp0 + tmp2, tmp1 + tmp3
    z5 = (z3 + z4) * FIX_1_175875602
    tmp0 = tmp0 * FIX_0_298631336
    tmp1 = tmp1 * FIX_2_053119869
    tmp2 = tmp2 * FIX_3_072711026
    tmp3 = tmp3 * FIX_1_501321110
    z1 = z1 * -FIX_0_899976223
    z2 = z2 * -FIX_2_562915447
    z3 = z3 * -FIX_1_961570560
    z4 = z4 * -FIX_0_390180644
    z3 = z3 + z5
    z4 = z4 + z5
    tmp0 = tmp0 + (z1 + z3)
    tmp1 = tmp1 + (z2 + z4)
    tmp2 = tmp2 + (z2 + z3)
    tmp3 = tmp3 + (z1 + z4)

    for a, b in ((tmp10, tmp3), (tmp11, tmp2), (tmp12, tmp1), (tmp13, tmp0)):
        a + b
        a - b


def main():
    idct_1d([Linear(1 if k == i else 0 for k in range(8)) for i in range(8)])
    largest = max(abs(c) for v in values for c in v.c)
    int32_max = 2**31 - 1
    print("largest coefficient:", largest)
    # the descale adds half of the bits it drops, 2^(shift - 1)
    print("IDCT_PASS1_LIMIT =", (int32_max - (1 << (CONST_BITS - PASS1_BITS - 1))) // largest)
    print("IDCT_PASS2_LIMIT =", (int32_max - (1 << (CONST_BITS + PASS1_BITS + 3 - 1))) // largest)


if __name__ == "__main__":
    main()
