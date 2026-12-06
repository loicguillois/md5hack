/*
 * md5hack_cpu.c — CPU-only MD5 bruteforce cracker (single-threaded)
 *
 * ═══════════════════════════════════════════════════════════════════════
 * PURPOSE
 * ═══════════════════════════════════════════════════════════════════════
 *
 * This is the pure C, CPU-only version of md5hack. It implements the
 * exact same bruteforce algorithm as the CUDA version but runs on a
 * single CPU core. The goal is to compare performance and demonstrate
 * why GPU acceleration matters for hash cracking:
 *
 *   CPU (single core): ~30–60 million MD5/s
 *   GPU (GTX 1080):    ~1,500 million MD5/s  →  ~30x faster
 *
 * The algorithm is identical:
 *   1. Generate all possible passwords of a given length
 *   2. Compute MD5 for each candidate
 *   3. Compare with the target hash
 *   4. Stop when found
 *
 * The only difference is execution: sequential on CPU vs. massively
 * parallel on GPU (2 million threads simultaneously).
 *
 * Usage: ./md5hack_cpu <md5_hash> <password_length>
 *
 * Example:
 *   ./md5hack_cpu 202cb962ac59075b964b07152d234b70 3    → finds "123"
 *   ./md5hack_cpu a906449d5769fa7361d7ecc6aa3f6d28 6    → finds "123abc"
 */

/* On Windows/MSVC, silence deprecation warnings for sscanf etc. */
#ifdef _WIN32
#  define _CRT_SECURE_NO_WARNINGS 1
#else
/* Enable POSIX extensions for clock_gettime / CLOCK_MONOTONIC */
#  define _POSIX_C_SOURCE 199309L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

/* ═══════════════════════════════════════════════════════════════════════
 * PORTABLE MONOTONIC TIMER
 * ═══════════════════════════════════════════════════════════════════════
 *
 * clock_gettime(CLOCK_MONOTONIC) is POSIX-only. On Windows we use
 * QueryPerformanceCounter instead. monotonic_seconds() returns a
 * monotonically increasing time in seconds (the absolute origin is
 * arbitrary; only differences are meaningful).
 */
#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
static double monotonic_seconds(void) {
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart;
}
#else
static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* ═══════════════════════════════════════════════════════════════════════
 * MD5 IMPLEMENTATION (RFC 1321)
 * ═══════════════════════════════════════════════════════════════════════
 *
 * Same algorithm as the CUDA version (md5_gpu.cuh), but using plain C.
 * On CPU there's no __device__, __constant__, or register pressure —
 * the compiler handles register allocation automatically.
 */

/* Left rotate (circular shift) — same as GPU version */
static inline uint32_t rotl(uint32_t x, uint32_t n) {
    return (x << n) | (x >> (32 - n));
}

/* MD5 auxiliary functions — pure bitwise, no branches */
#define F(x, y, z) (((x) & (y)) | (~(x) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & ~(z)))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | ~(z)))

/* MD5 round step macro */
#define MD5_STEP(func, a, b, c, d, k, s, t) \
    (a) += func((b), (c), (d)) + (k) + (t); \
    (a) = rotl((a), (s)); \
    (a) += (b);

/* Sine-derived constants T[i] = floor(2^32 * |sin(i+1)|) */
static const uint32_t T[64] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
    0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
    0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
    0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
    0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
    0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
    0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
    0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
};

/*
 * md5_hash — Compute the MD5 digest of a message up to MAX_PASSWORD_LEN bytes
 *
 * Processes the message in 512-bit (64-byte) blocks with standard RFC 1321
 * padding, so messages that span two blocks (56–64+ bytes) are handled
 * correctly — not just the single-block (≤ 55 byte) case.
 *
 * Identical algorithm to the GPU version (md5_gpu.cuh).
 */
static void md5_hash(const uint8_t *msg, uint32_t len, uint32_t out[4]) {
    /* Running MD5 state (RFC 1321 initial values) */
    uint32_t h0 = 0x67452301;
    uint32_t h1 = 0xefcdab89;
    uint32_t h2 = 0x98badcfe;
    uint32_t h3 = 0x10325476;

    /* Number of 64-byte blocks after padding (0x80 marker + 8-byte length):
     * the smallest count whose capacity covers len + 9 bytes. */
    uint32_t nblocks = (len + 8) / 64 + 1;
    uint64_t bitlen  = (uint64_t)len * 8;

    for (uint32_t blk = 0; blk < nblocks; blk++) {
        uint32_t M[16];
        for (int i = 0; i < 16; i++) M[i] = 0;

        /* Fill this block: message bytes, the 0x80 end marker at byte
         * offset 'len', zero padding elsewhere (little-endian word order). */
        uint32_t base = blk * 64;
        for (uint32_t i = 0; i < 64; i++) {
            uint32_t gi = base + i;
            uint32_t bval;
            if (gi < len)        bval = msg[gi];
            else if (gi == len)  bval = 0x80;
            else                 bval = 0;
            M[i >> 2] |= bval << ((i & 3) << 3);
        }

        /* The 64-bit message length (in bits) goes in the final block */
        if (blk == nblocks - 1) {
            M[14] = (uint32_t)(bitlen & 0xffffffffu);
            M[15] = (uint32_t)(bitlen >> 32);
        }

        /* Per-block working state, seeded from the running hash */
        uint32_t a = h0;
        uint32_t b = h1;
        uint32_t c = h2;
        uint32_t d = h3;

    /* Round 1: F function */
    MD5_STEP(F, a, b, c, d, M[ 0],  7, T[ 0])
    MD5_STEP(F, d, a, b, c, M[ 1], 12, T[ 1])
    MD5_STEP(F, c, d, a, b, M[ 2], 17, T[ 2])
    MD5_STEP(F, b, c, d, a, M[ 3], 22, T[ 3])
    MD5_STEP(F, a, b, c, d, M[ 4],  7, T[ 4])
    MD5_STEP(F, d, a, b, c, M[ 5], 12, T[ 5])
    MD5_STEP(F, c, d, a, b, M[ 6], 17, T[ 6])
    MD5_STEP(F, b, c, d, a, M[ 7], 22, T[ 7])
    MD5_STEP(F, a, b, c, d, M[ 8],  7, T[ 8])
    MD5_STEP(F, d, a, b, c, M[ 9], 12, T[ 9])
    MD5_STEP(F, c, d, a, b, M[10], 17, T[10])
    MD5_STEP(F, b, c, d, a, M[11], 22, T[11])
    MD5_STEP(F, a, b, c, d, M[12],  7, T[12])
    MD5_STEP(F, d, a, b, c, M[13], 12, T[13])
    MD5_STEP(F, c, d, a, b, M[14], 17, T[14])
    MD5_STEP(F, b, c, d, a, M[15], 22, T[15])

    /* Round 2: G function */
    MD5_STEP(G, a, b, c, d, M[ 1],  5, T[16])
    MD5_STEP(G, d, a, b, c, M[ 6],  9, T[17])
    MD5_STEP(G, c, d, a, b, M[11], 14, T[18])
    MD5_STEP(G, b, c, d, a, M[ 0], 20, T[19])
    MD5_STEP(G, a, b, c, d, M[ 5],  5, T[20])
    MD5_STEP(G, d, a, b, c, M[10],  9, T[21])
    MD5_STEP(G, c, d, a, b, M[15], 14, T[22])
    MD5_STEP(G, b, c, d, a, M[ 4], 20, T[23])
    MD5_STEP(G, a, b, c, d, M[ 9],  5, T[24])
    MD5_STEP(G, d, a, b, c, M[14],  9, T[25])
    MD5_STEP(G, c, d, a, b, M[ 3], 14, T[26])
    MD5_STEP(G, b, c, d, a, M[ 8], 20, T[27])
    MD5_STEP(G, a, b, c, d, M[13],  5, T[28])
    MD5_STEP(G, d, a, b, c, M[ 2],  9, T[29])
    MD5_STEP(G, c, d, a, b, M[ 7], 14, T[30])
    MD5_STEP(G, b, c, d, a, M[12], 20, T[31])

    /* Round 3: H function */
    MD5_STEP(H, a, b, c, d, M[ 5],  4, T[32])
    MD5_STEP(H, d, a, b, c, M[ 8], 11, T[33])
    MD5_STEP(H, c, d, a, b, M[11], 16, T[34])
    MD5_STEP(H, b, c, d, a, M[14], 23, T[35])
    MD5_STEP(H, a, b, c, d, M[ 1],  4, T[36])
    MD5_STEP(H, d, a, b, c, M[ 4], 11, T[37])
    MD5_STEP(H, c, d, a, b, M[ 7], 16, T[38])
    MD5_STEP(H, b, c, d, a, M[10], 23, T[39])
    MD5_STEP(H, a, b, c, d, M[13],  4, T[40])
    MD5_STEP(H, d, a, b, c, M[ 0], 11, T[41])
    MD5_STEP(H, c, d, a, b, M[ 3], 16, T[42])
    MD5_STEP(H, b, c, d, a, M[ 6], 23, T[43])
    MD5_STEP(H, a, b, c, d, M[ 9],  4, T[44])
    MD5_STEP(H, d, a, b, c, M[12], 11, T[45])
    MD5_STEP(H, c, d, a, b, M[15], 16, T[46])
    MD5_STEP(H, b, c, d, a, M[ 2], 23, T[47])

    /* Round 4: I function */
    MD5_STEP(I, a, b, c, d, M[ 0],  6, T[48])
    MD5_STEP(I, d, a, b, c, M[ 7], 10, T[49])
    MD5_STEP(I, c, d, a, b, M[14], 15, T[50])
    MD5_STEP(I, b, c, d, a, M[ 5], 21, T[51])
    MD5_STEP(I, a, b, c, d, M[12],  6, T[52])
    MD5_STEP(I, d, a, b, c, M[ 3], 10, T[53])
    MD5_STEP(I, c, d, a, b, M[10], 15, T[54])
    MD5_STEP(I, b, c, d, a, M[ 1], 21, T[55])
    MD5_STEP(I, a, b, c, d, M[ 8],  6, T[56])
    MD5_STEP(I, d, a, b, c, M[15], 10, T[57])
    MD5_STEP(I, c, d, a, b, M[ 6], 15, T[58])
    MD5_STEP(I, b, c, d, a, M[13], 21, T[59])
    MD5_STEP(I, a, b, c, d, M[ 4],  6, T[60])
    MD5_STEP(I, d, a, b, c, M[11], 10, T[61])
    MD5_STEP(I, c, d, a, b, M[ 2], 15, T[62])
    MD5_STEP(I, b, c, d, a, M[ 9], 21, T[63])

    /* Final addition */
        /* Merkle–Damgård: fold this block's result into the running state */
        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
    }

    out[0] = h0;
    out[1] = h1;
    out[2] = h2;
    out[3] = h3;
}

/* ═══════════════════════════════════════════════════════════════════════
 * CHARACTER SETS AND CANDIDATE GENERATION
 * ═══════════════════════════════════════════════════════════════════════
 *
 * Two charsets are available (same as the CUDA version):
 *   default : a-z A-Z 0-9        (62 characters)
 *   --hex   : 0-9 a-f            (16 characters, lowercase hex digits)
 *
 * In addition, a fixed prefix and/or suffix can be pinned: only the
 * middle characters are brute-forced. The total password length is the
 * value passed on the command line; prefix + middle + suffix = length.
 */

#define FULL_CHARSET_SIZE 62
#define HEX_CHARSET_SIZE  16
#define MAX_PASSWORD_LEN  64

static const char full_charset[FULL_CHARSET_SIZE] = {
    'a','b','c','d','e','f','g','h','i','j','k','l','m',
    'n','o','p','q','r','s','t','u','v','w','x','y','z',
    'A','B','C','D','E','F','G','H','I','J','K','L','M',
    'N','O','P','Q','R','S','T','U','V','W','X','Y','Z',
    '0','1','2','3','4','5','6','7','8','9'
};

static const char hex_charset[HEX_CHARSET_SIZE] = {
    '0','1','2','3','4','5','6','7','8','9',
    'a','b','c','d','e','f'
};

/* Return the position of c in the charset, or -1 if not present */
static int char_in_charset(char c, const char *cs, int n) {
    for (int i = 0; i < n; i++) {
        if (cs[i] == c) return i;
    }
    return -1;
}

/*
 * A cracking job: which charset to use, the fixed prefix/suffix, and how
 * many middle characters are brute-forced. Shared shape with the GPU
 * version (there the same data lives in __constant__ memory).
 */
typedef struct {
    const char *charset;      /* active charset                         */
    int   charset_size;       /* number of characters in it             */
    uint8_t prefix[64];       /* fixed leading characters               */
    int   prefix_len;
    uint8_t suffix[64];       /* fixed trailing characters              */
    int   suffix_len;
    int   mid_len;            /* number of brute-forced middle chars    */
    int   total_len;          /* prefix_len + mid_len + suffix_len      */
} job_t;

/*
 * Convert a middle-index into a full candidate: prefix, then the middle
 * characters (base-N encoding of idx), then suffix. 'out' receives
 * total_len bytes (no terminator).
 */
static void index_to_candidate(uint64_t idx, const job_t *j, uint8_t *out) {
    int p = j->prefix_len;
    for (int i = 0; i < p; i++) {
        out[i] = j->prefix[i];
    }
    for (int i = 0; i < j->mid_len; i++) {
        out[p + i] = (uint8_t)j->charset[idx % j->charset_size];
        idx /= j->charset_size;
    }
    int s = p + j->mid_len;
    for (int i = 0; i < j->suffix_len; i++) {
        out[s + i] = j->suffix[i];
    }
}

/* ═══════════════════════════════════════════════════════════════════════
 * HOST UTILITIES
 * ═══════════════════════════════════════════════════════════════════════ */

/* Parse a 32-character hex string into 4 x uint32_t (little-endian) */
static int hex_to_hash(const char *hex, uint32_t out[4]) {
    if (strlen(hex) != 32) return -1;

    for (int i = 0; i < 4; i++) {
        out[i] = 0;
        for (int j = 0; j < 4; j++) {
            unsigned int byte_val;
            char tmp[3] = { hex[i * 8 + j * 2], hex[i * 8 + j * 2 + 1], '\0' };
            if (sscanf(tmp, "%02x", &byte_val) != 1) return -1;
            out[i] |= byte_val << (j * 8);
        }
    }
    return 0;
}

/* Compute charset_size^mid_len (the number of candidates to test).
 * Sets *overflow to 1 if the result does not fit in uint64_t. */
static uint64_t compute_keyspace(int charset_size, int mid_len, int *overflow) {
    uint64_t total = 1;
    *overflow = 0;
    for (int i = 0; i < mid_len; i++) {
        if (total > UINT64_MAX / (uint64_t)charset_size) {
            *overflow = 1;
            return 0;
        }
        total *= (uint64_t)charset_size;
    }
    return total;
}

/* ═══════════════════════════════════════════════════════════════════════
 * MAIN — SEQUENTIAL BRUTEFORCE ON CPU
 * ═══════════════════════════════════════════════════════════════════════
 *
 * Unlike the GPU version which launches millions of threads, this
 * version tests candidates one at a time in a simple for loop.
 * The algorithm is identical — only the parallelism is missing.
 *
 * This makes it easy to see the GPU speedup: same code, same results,
 * vastly different execution time.
 */

int main(int argc, char *argv[]) {

    /* ── Argument parsing ────────────────────────────────────────────
     *
     *   md5hack_cpu <md5_hash> <length> [--hex] [--prefix STR] [--suffix STR]
     *
     * The two positional arguments (hash and length) may appear in any
     * order relative to the flags.
     */
    const char *hex_hash   = NULL;
    int         length     = -1;
    int         hex_mode   = 0;
    const char *prefix_arg = "";
    const char *suffix_arg = "";
    int         positional = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--hex") == 0) {
            hex_mode = 1;
        } else if (strcmp(argv[i], "--prefix") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "Error: --prefix requires a value\n");
                return 1;
            }
            prefix_arg = argv[i];
        } else if (strcmp(argv[i], "--suffix") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "Error: --suffix requires a value\n");
                return 1;
            }
            suffix_arg = argv[i];
        } else if (argv[i][0] == '-' && argv[i][1] == '-') {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            return 1;
        } else if (positional == 0) {
            hex_hash = argv[i];
            positional++;
        } else if (positional == 1) {
            length = atoi(argv[i]);
            positional++;
        } else {
            fprintf(stderr, "Error: too many arguments\n");
            return 1;
        }
    }

    if (positional != 2 || hex_hash == NULL) {
        fprintf(stderr,
            "Usage: %s <md5_hash> <length> [--hex] [--prefix STR] [--suffix STR]\n",
            argv[0]);
        fprintf(stderr, "  md5_hash : 32-character hex MD5 hash to crack\n");
        fprintf(stderr, "  length   : total password length (1-%d)\n", MAX_PASSWORD_LEN);
        fprintf(stderr, "  --hex    : use the 0-9 a-f charset (16 chars) instead of a-z A-Z 0-9\n");
        fprintf(stderr, "  --prefix : fixed leading characters (must be in the active charset)\n");
        fprintf(stderr, "  --suffix : fixed trailing characters (must be in the active charset)\n");
        fprintf(stderr, "\nExamples:\n");
        fprintf(stderr, "  %s 202cb962ac59075b964b07152d234b70 3\n", argv[0]);
        fprintf(stderr, "  %s 900150983cd24fb0d6963f7d28e17f72 3 --hex\n", argv[0]);
        fprintf(stderr, "  %s <hash> 6 --prefix AZ --suffix 8\n", argv[0]);
        return 1;
    }

    if (length < 1 || length > MAX_PASSWORD_LEN) {
        fprintf(stderr, "Error: length must be between 1 and %d\n", MAX_PASSWORD_LEN);
        return 1;
    }

    uint32_t target[4];
    if (hex_to_hash(hex_hash, target) != 0) {
        fprintf(stderr, "Error: invalid MD5 hash (expected 32 hex characters)\n");
        return 1;
    }

    /* ── Build the job: charset + fixed prefix/suffix ───────────────── */
    const char *cs      = hex_mode ? hex_charset      : full_charset;
    int         cs_size = hex_mode ? HEX_CHARSET_SIZE : FULL_CHARSET_SIZE;
    const char *cs_name = hex_mode ? "0-9 a-f"        : "a-z A-Z 0-9";

    int plen = (int)strlen(prefix_arg);
    int slen = (int)strlen(suffix_arg);

    if (plen > MAX_PASSWORD_LEN || slen > MAX_PASSWORD_LEN ||
        plen + slen > length) {
        fprintf(stderr,
            "Error: prefix (%d) + suffix (%d) must not exceed length (%d)\n",
            plen, slen, length);
        return 1;
    }

    /* Validate that every fixed character belongs to the active charset */
    for (int i = 0; i < plen; i++) {
        if (char_in_charset(prefix_arg[i], cs, cs_size) < 0) {
            fprintf(stderr,
                "Error: prefix character '%c' is not in the %s charset\n",
                prefix_arg[i], cs_name);
            return 1;
        }
    }
    for (int i = 0; i < slen; i++) {
        if (char_in_charset(suffix_arg[i], cs, cs_size) < 0) {
            fprintf(stderr,
                "Error: suffix character '%c' is not in the %s charset\n",
                suffix_arg[i], cs_name);
            return 1;
        }
    }

    job_t job;
    job.charset      = cs;
    job.charset_size = cs_size;
    job.prefix_len   = plen;
    job.suffix_len   = slen;
    memcpy(job.prefix, prefix_arg, plen);
    memcpy(job.suffix, suffix_arg, slen);
    job.total_len    = length;
    job.mid_len      = length - plen - slen;

    int ks_overflow;
    uint64_t keyspace = compute_keyspace(cs_size, job.mid_len, &ks_overflow);
    if (ks_overflow) {
        fprintf(stderr,
            "Error: keyspace too large for %d brute-forced characters "
            "(reduce length or pin more characters via --prefix/--suffix)\n",
            job.mid_len);
        return 1;
    }

    /* Build a human-readable pattern like "AZ????8" */
    char pattern[80];
    {
        int k = 0;
        for (int i = 0; i < plen; i++)        pattern[k++] = prefix_arg[i];
        for (int i = 0; i < job.mid_len; i++) pattern[k++] = '?';
        for (int i = 0; i < slen; i++)        pattern[k++] = suffix_arg[i];
        pattern[k] = '\0';
    }

    printf("\n");
    printf("  md5hack_cpu - CPU MD5 cracker (single-threaded)\n");
    printf("  ==============================================\n");
    printf("  Target  : %s\n", hex_hash);
    printf("  Length  : %d\n", length);
    printf("  Charset : %s (%d chars)\n", cs_name, cs_size);
    if (plen || slen) {
        printf("  Prefix  : \"%.*s\" (%d)\n", plen, prefix_arg, plen);
        printf("  Suffix  : \"%.*s\" (%d)\n", slen, suffix_arg, slen);
        printf("  Pattern : %s  (%d chars to find)\n", pattern, job.mid_len);
    }
    printf("  Keyspace: %llu candidates\n",
           (unsigned long long)keyspace);
    printf("  ==============================================\n\n");

    double t_start = monotonic_seconds();

    /*
     * The main bruteforce loop: try every index from 0 to keyspace-1.
     *
     * On a modern CPU (single core, ~3-4 GHz), this achieves roughly
     * 30-60 million MD5 hashes per second. Compare that to ~1.5 billion
     * on a GTX 1080 — about 30x slower.
     *
     * For a 6-character password (56.8 billion candidates):
     *   CPU: ~56.8B / 50M = ~1136 seconds (~19 minutes)
     *   GPU: ~56.8B / 1.5B = ~38 seconds
     *
     * Progress is displayed every 10 million candidates to avoid
     * slowing down the loop with excessive printf calls.
     */
    uint8_t password[64];
    uint32_t hash[4];
    int found = 0;

    for (uint64_t idx = 0; idx < keyspace; idx++) {

        /* Generate candidate: prefix + middle(idx) + suffix */
        index_to_candidate(idx, &job, password);

        /* Compute MD5 over the full (total_len) candidate */
        md5_hash(password, (uint32_t)job.total_len, hash);

        /* Compare with target */
        if (hash[0] == target[0] && hash[1] == target[1] &&
            hash[2] == target[2] && hash[3] == target[3]) {

            /* Found it! */
            double elapsed = monotonic_seconds() - t_start;

            char result[65];
            for (int i = 0; i < job.total_len; i++) result[i] = (char)password[i];
            result[job.total_len] = '\0';

            printf("\r  [100.0%%] %llu / %llu  |  %.2f MH/s  |  %.1fs\n\n",
                   (unsigned long long)(idx + 1),
                   (unsigned long long)keyspace,
                   (idx + 1) / elapsed / 1e6,
                   elapsed);
            printf("  FOUND: \"%s\"\n", result);
            printf("  Time : %.3f seconds\n", elapsed);
            found = 1;
            break;
        }

        /* Progress display every 10 million candidates */
        if ((idx & 0xFFFFFF) == 0 && idx > 0) {
            double elapsed = monotonic_seconds() - t_start;
            double speed = idx / elapsed;
            double pct = 100.0 * idx / keyspace;

            printf("\r  [%5.1f%%] %llu / %llu  |  %.2f MH/s  |  %.1fs",
                   pct,
                   (unsigned long long)idx,
                   (unsigned long long)keyspace,
                   speed / 1e6,
                   elapsed);
            fflush(stdout);
        }
    }

    if (!found) {
        printf("\n\n  Password not found in keyspace.\n");
    }

    return found ? 0 : 1;
}
