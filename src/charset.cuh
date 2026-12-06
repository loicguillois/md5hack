/*
 * charset.cuh — Password candidate generation from CUDA thread index
 *
 * ═══════════════════════════════════════════════════════════════════════
 * THE KEY IDEA: INDEX → PASSWORD MAPPING
 * ═══════════════════════════════════════════════════════════════════════
 *
 * In a bruteforce attack, we need to try every possible password. With
 * CUDA, each thread gets a unique integer index. The question is: how
 * do we turn that integer into a password string?
 *
 * The answer: treat the index as a number in base N (where N = charset
 * size) and convert each "digit" to the corresponding character.
 *
 * It works exactly like counting in a different base:
 *
 *   Decimal (base 10):  0, 1, 2, ..., 9, 10, 11, ...
 *   Binary (base 2):    0, 1, 10, 11, 100, 101, ...
 *   Base-62 (our case):  a, b, c, ..., 9, ba, bb, bc, ...
 *
 * Example with a tiny charset "abc" (N=3), password length 2:
 *
 *   Index │ idx%3 │ idx/3%3 │ Password
 *   ──────┼───────┼─────────┼─────────
 *     0   │  0(a) │  0(a)   │  "aa"
 *     1   │  1(b) │  0(a)   │  "ba"
 *     2   │  2(c) │  0(a)   │  "ca"
 *     3   │  0(a) │  1(b)   │  "ab"
 *     4   │  1(b) │  1(b)   │  "bb"
 *     5   │  2(c) │  1(b)   │  "cb"
 *     6   │  0(a) │  2(c)   │  "ac"
 *     7   │  1(b) │  2(c)   │  "bc"
 *     8   │  2(c) │  2(c)   │  "cc"
 *
 *   Total: 3^2 = 9 candidates → covers the entire keyspace.
 *
 * With our real charset of 62 characters and length 6, thread index
 * 1,000,000 produces candidate "qerpa" + one more character — each
 * thread gets a unique, deterministic password with no overlap.
 *
 * ═══════════════════════════════════════════════════════════════════════
 * WHY __constant__ MEMORY FOR THE CHARSET?
 * ═══════════════════════════════════════════════════════════════════════
 *
 * The charset is accessed by every thread but never modified.
 * __constant__ memory is perfect for this:
 *   - Cached in each SM's constant cache (8 KB, very fast)
 *   - When all 32 threads in a warp access the same address, it's
 *     served in a single cycle (broadcast)
 *   - Even when threads access different addresses (like charset[idx%62]),
 *     the constant cache serializes but stays much faster than global mem
 *
 * Alternative: we could hardcode the charset as a local array, but then
 * it would consume 62 bytes of register space PER THREAD, reducing
 * occupancy. Constant memory is the better trade-off.
 */

#ifndef CHARSET_CUH
#define CHARSET_CUH

#include <cstdint>

/* ═══════════════════════════════════════════════════════════════════════
 * CHARACTER SET DEFINITION
 * ═══════════════════════════════════════════════════════════════════════
 *
 * We use alphanumeric characters: a-z (26) + A-Z (26) + 0-9 (10) = 62.
 *
 * Keyspace sizes for different password lengths:
 *   Length 1:  62
 *   Length 2:  3,844
 *   Length 3:  238,328
 *   Length 4:  14,776,336
 *   Length 5:  916,132,832
 *   Length 6:  56,800,235,584          (~57 billion)
 *   Length 7:  3,521,614,606,208       (~3.5 trillion)
 *   Length 8:  218,340,105,584,896     (~218 trillion)
 */
#define FULL_CHARSET_SIZE 62
#define HEX_CHARSET_SIZE  16
#define MAX_CHARSET_SIZE  62   /* buffer size for the active charset   */
#define MAX_PASSWORD_LEN  64

/*
 * Host-side charset tables. The active one (default or --hex) is copied
 * into the device constant d_charset at startup via cudaMemcpyToSymbol.
 */
static const char full_charset[FULL_CHARSET_SIZE] = {
    /* Lowercase letters (indices 0–25) */
    'a','b','c','d','e','f','g','h','i','j','k','l','m',
    'n','o','p','q','r','s','t','u','v','w','x','y','z',
    /* Uppercase letters (indices 26–51) */
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    /* Digits (indices 52–61) */
    '0','1','2','3','4','5','6','7','8','9'
};

/* 0-9 a-f — valid lowercase hexadecimal digits (16 characters) */
static const char hex_charset[HEX_CHARSET_SIZE] = {
    '0','1','2','3','4','5','6','7','8','9',
    'a','b','c','d','e','f'
};

/* Return the position of c in a charset, or -1 if absent (host helper) */
static int char_in_charset(char c, const char *cs, int n) {
    for (int i = 0; i < n; i++) {
        if (cs[i] == c) return i;
    }
    return -1;
}

/* ═══════════════════════════════════════════════════════════════════════
 * DEVICE JOB DESCRIPTION (CONSTANT MEMORY)
 * ═══════════════════════════════════════════════════════════════════════
 *
 * The active charset, the fixed prefix/suffix, and the derived lengths
 * all live in __constant__ memory — broadcast to every thread in a warp
 * at register speed. The host fills these with cudaMemcpyToSymbol before
 * launching the kernels.
 */
__constant__ char    d_charset[MAX_CHARSET_SIZE];
__constant__ int     d_charset_size;
__constant__ uint8_t d_prefix[64];
__constant__ int     d_prefix_len;
__constant__ uint8_t d_suffix[64];
__constant__ int     d_suffix_len;
__constant__ int     d_mid_len;    /* number of brute-forced middle chars */
__constant__ int     d_total_len;  /* prefix_len + mid_len + suffix_len   */

/* ═══════════════════════════════════════════════════════════════════════
 * INDEX-TO-PASSWORD CONVERSION
 * ═══════════════════════════════════════════════════════════════════════
 *
 * __device__      : this function runs on the GPU only
 * __forceinline__ : the compiler MUST inline it at the call site
 *                   (eliminates function call overhead — important since
 *                   this is called billions of times)
 *
 * The algorithm is just repeated division:
 *   - Take idx modulo 62 → index into charset → first character
 *   - Divide idx by 62
 *   - Take modulo 62 again → second character
 *   - Repeat for each position
 *
 * The candidate is assembled as: prefix + middle(idx) + suffix.
 * The prefix and suffix are fixed (from constant memory); only the
 * middle d_mid_len characters are derived from the thread's index.
 * 'out' receives d_total_len bytes (no terminator).
 *
 * The loop bounds (d_prefix_len, d_mid_len, d_suffix_len) are uniform
 * across every thread in a warp, so there is no warp divergence and
 * reads come from the fast constant-memory cache.
 */
__device__ __forceinline__
void index_to_candidate(uint64_t idx, uint8_t *out) {
    int p = d_prefix_len;
    for (int i = 0; i < p; i++) {
        out[i] = d_prefix[i];
    }
    for (int i = 0; i < d_mid_len; i++) {
        out[p + i] = (uint8_t)d_charset[idx % d_charset_size];
        idx /= d_charset_size;
    }
    int s = p + d_mid_len;
    for (int i = 0; i < d_suffix_len; i++) {
        out[s + i] = d_suffix[i];
    }
}

#endif /* CHARSET_CUH */
