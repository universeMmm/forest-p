#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>

#if !defined(FP_FORCE_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define FP_NEON 1
#endif

#ifdef _MSC_VER
#define FP_RESTRICT __restrict
#else
#define FP_RESTRICT restrict
#endif

#define MAX_RAW_BYTES (64 * 1024 * 1024)

/* Use the little-endian FP32 byte layout without converting to floating point. */
static void split_words(const uint8_t *FP_RESTRICT raw, uint8_t *FP_RESTRICT rest,
                        uint8_t *FP_RESTRICT exponent, size_t words) {
    size_t index = 0;
#ifdef FP_NEON
    uint8x16_t high = vdupq_n_u8(128);
    for (; words - index >= 16; index += 16) {
        uint8x16x4_t source = vld4q_u8(raw + 4 * index);
        uint8x16_t only_exponent = vorrq_u8(vshlq_n_u8(source.val[3], 1), vshrq_n_u8(source.val[2], 7));
        uint8x16x3_t others = {{source.val[0], source.val[1], vbslq_u8(high, source.val[3], source.val[2])}};
        vst1q_u8(exponent + index, only_exponent);
        vst3q_u8(rest + 3 * index, others);
    }
#endif
    for (; index < words; ++index) {
        const uint8_t *word = raw + 4 * index;
        uint8_t *output = rest + 3 * index;
        exponent[index] = (uint8_t)((word[3] << 1) | (word[2] >> 7));
        output[0] = word[0];
        output[1] = word[1];
        output[2] = (uint8_t)((word[2] & 127) | (word[3] & 128));
    }
}

static void merge_words(const uint8_t *FP_RESTRICT rest, const uint8_t *FP_RESTRICT exponent,
                        uint8_t *FP_RESTRICT raw, size_t words) {
    size_t index = 0;
#ifdef FP_NEON
    uint8x16_t high = vdupq_n_u8(128), one = vdupq_n_u8(1);
    for (; words - index >= 16; index += 16) {
        uint8x16_t exp = vld1q_u8(exponent + index);
        uint8x16x3_t others = vld3q_u8(rest + 3 * index);
        uint8x16_t third = vbslq_u8(high, vshlq_n_u8(vandq_u8(exp, one), 7), others.val[2]);
        uint8x16_t fourth = vbslq_u8(high, others.val[2], vshrq_n_u8(exp, 1));
        uint8x16x4_t output = {{others.val[0], others.val[1], third, fourth}};
        vst4q_u8(raw + 4 * index, output);
    }
#endif
    for (; index < words; ++index) {
        const uint8_t *input = rest + 3 * index;
        unsigned exp = exponent[index];
        uint8_t *word = raw + 4 * index;
        word[0] = input[0];
        word[1] = input[1];
        word[2] = (uint8_t)((input[2] & 127) | ((exp & 1) << 7));
        word[3] = (uint8_t)((input[2] & 128) | (exp >> 1));
    }
}

static int overlaps(const Py_buffer *left, const Py_buffer *right) {
    uintptr_t a = (uintptr_t)left->buf, b = (uintptr_t)right->buf;
    return a <= b ? b - a < (uintptr_t)left->len : a - b < (uintptr_t)right->len;
}

static int validate_planes(const Py_buffer *raw, const Py_buffer *rest, const Py_buffer *exponent) {
    Py_ssize_t words = raw->len / 4;
    if (raw->len <= 0 || raw->len > MAX_RAW_BYTES || raw->len % 4 ||
            rest->len != 3 * words || exponent->len != words) {
        PyErr_SetString(PyExc_ValueError, "Invalid FP32 and exponent-plane buffer lengths");
        return 0;
    }
    if (overlaps(raw, rest) || overlaps(raw, exponent) || overlaps(rest, exponent)) {
        PyErr_SetString(PyExc_ValueError, "Exponent-plane buffers must not overlap");
        return 0;
    }
    return 1;
}

static PyObject *split_into(PyObject *module, PyObject *args) {
    Py_buffer raw, rest, exponent;
    int valid;
    (void)module;
    if (!PyArg_ParseTuple(args, "y*w*w*:split_into", &raw, &rest, &exponent)) return NULL;
    valid = validate_planes(&raw, &rest, &exponent);
    if (valid) {
        Py_BEGIN_ALLOW_THREADS
        split_words(raw.buf, rest.buf, exponent.buf, (size_t)exponent.len);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&exponent);
    PyBuffer_Release(&rest);
    PyBuffer_Release(&raw);
    if (!valid) return NULL;
    Py_RETURN_NONE;
}

static PyObject *merge_into(PyObject *module, PyObject *args) {
    Py_buffer rest, exponent, raw;
    int valid;
    (void)module;
    if (!PyArg_ParseTuple(args, "y*y*w*:merge_into", &rest, &exponent, &raw)) return NULL;
    valid = validate_planes(&raw, &rest, &exponent);
    if (valid) {
        Py_BEGIN_ALLOW_THREADS
        merge_words(rest.buf, exponent.buf, raw.buf, (size_t)exponent.len);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&raw);
    PyBuffer_Release(&exponent);
    PyBuffer_Release(&rest);
    if (!valid) return NULL;
    Py_RETURN_NONE;
}

static PyObject *xor_plane_into(PyObject *module, PyObject *args) {
    Py_buffer delta, before, output;
    Py_ssize_t offset;
    (void)module;
    if (!PyArg_ParseTuple(args, "y*y*w*n:xor_plane_into", &delta, &before, &output, &offset))
        return NULL;

    int valid = before.len == output.len && output.len > 0 && output.len % 4 == 0 &&
        offset >= 0 && offset < output.len && delta.len > 0 &&
        delta.len - 1 <= (output.len - 1 - offset) / 4 &&
        !overlaps(&delta, &output) && !overlaps(&before, &output);
    if (valid) {
        const uint8_t *plane = delta.buf;
        const uint8_t *base = before.buf;
        uint8_t *destination = output.buf;
        /* Keep the GIL while writing to a caller-owned mutable buffer. */
        for (Py_ssize_t index = 0; index < delta.len; ++index) {
            const Py_ssize_t position = offset + 4 * index;
            destination[position] = (uint8_t)(base[position] ^ plane[index]);
        }
    } else {
        PyErr_SetString(PyExc_ValueError, "Invalid or overlapping weight-plane buffers");
    }

    PyBuffer_Release(&output);
    PyBuffer_Release(&before);
    PyBuffer_Release(&delta);
    if (!valid) return NULL;
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"split_into", split_into, METH_VARARGS, "Split raw FP32 bytes into disjoint writable planes."},
    {"merge_into", merge_into, METH_VARARGS, "Restore raw FP32 bytes into a disjoint writable buffer."},
    {"xor_plane_into", xor_plane_into, METH_VARARGS, "Apply a weight byte-plane slice to a disjoint writable buffer."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_exact_gradient_planes", NULL, -1, methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__exact_gradient_planes(void) {
#ifdef FP_NEON
    const char *backend = "neon";
#else
    const char *backend = "scalar";
#endif
    PyObject *result = PyModule_Create(&module);
    if (result == NULL) return NULL;
    if (PyModule_AddStringConstant(result, "backend", backend) < 0) {
        Py_DECREF(result);
        return NULL;
    }
    return result;
}
