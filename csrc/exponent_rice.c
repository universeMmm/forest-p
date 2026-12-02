#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

#define TABLE_BYTES 256u
#define MAX_STATE_BYTES (64u * 1024u * 1024u)
#define ESCAPE 31u

static uint32_t load_word(const unsigned char *src) {
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static void store_word(unsigned char *dest, uint32_t value) {
    dest[0] = (unsigned char)value;
    dest[1] = (unsigned char)(value >> 8);
    dest[2] = (unsigned char)(value >> 16);
    dest[3] = (unsigned char)(value >> 24);
}

static int valid_size(Py_ssize_t size) {
    return size > 0 && size <= MAX_STATE_BYTES && size % 4 == 0;
}

static int valid_table(const unsigned char *table) {
    for (unsigned i = 0; i < TABLE_BYTES; ++i) {
        if (table[i] > 31) return 0;
    }
    return 1;
}

static uint32_t bit_mask(unsigned bits) {
    return bits == 32 ? UINT32_MAX : ((UINT32_C(1) << bits) - 1);
}

struct writer {
    unsigned char *next, *end;
    uint64_t buffer;
    unsigned used;
};

/* Values use at most 63 bits. Keep at most seven buffered bits between words. */
static int write_bits(struct writer *writer, uint64_t value, unsigned width) {
    unsigned used = writer->used;
    uint64_t combined = (value << used) | writer->buffer;
    unsigned total = width + used;
    unsigned bytes = total / 8;
    if ((size_t)(writer->end - writer->next) < bytes) return 0;
    for (unsigned i = 0; i < bytes; ++i) {
        *writer->next++ = (unsigned char)combined;
        combined >>= 8;
    }
    writer->used = total % 8;
    writer->buffer = bytes == 8 ? value >> (64 - used) : combined;
    return 1;
}

static size_t pack_delta(const unsigned char *prior, const unsigned char *target, size_t size,
                         const unsigned char *table, unsigned char *output, size_t capacity) {
    struct writer writer = {output + TABLE_BYTES, output + capacity, 0, 0};
    memcpy(output, table, TABLE_BYTES);
    for (size_t at = 0; at < size; at += 4) {
        uint32_t previous = load_word(prior + at);
        uint32_t delta = load_word(target + at) - previous;
        uint32_t value = (delta << 1) ^ (UINT32_C(0) - (delta >> 31));
        unsigned k = table[(previous >> 23) & 255];
        uint32_t q = value >> k;
        uint64_t code;
        unsigned width;
        if (q < ESCAPE) {
            code = ((uint64_t)(value & bit_mask(k)) << (q + 1)) | bit_mask(q);
            width = q + 1 + k;
        } else {
            code = ((uint64_t)value << ESCAPE) | bit_mask(ESCAPE);
            width = ESCAPE + 32;
        }
        if (!write_bits(&writer, code, width)) return 0;
    }
    if (writer.used) {
        if (writer.next == writer.end) return 0;
        *writer.next++ = (unsigned char)writer.buffer;
    }
    return (size_t)(writer.next - output);
}

struct reader {
    const unsigned char *next, *end;
    uint64_t buffer;
    unsigned used;
};

static void fill_bits(struct reader *reader) {
    if ((size_t)(reader->end - reader->next) >= 4) {
        reader->buffer |= (uint64_t)load_word(reader->next) << reader->used;
        reader->next += 4;
        reader->used += 32;
    } else {
        while (reader->next != reader->end) {
            reader->buffer |= (uint64_t)*reader->next++ << reader->used;
            reader->used += 8;
        }
    }
}

static int read_bits(struct reader *reader, unsigned width, uint32_t *value) {
    if (reader->used < width) fill_bits(reader);
    if (reader->used < width) return 0;
    *value = (uint32_t)reader->buffer & bit_mask(width);
    reader->buffer >>= width;
    reader->used -= width;
    return 1;
}

static unsigned trailing_ones(uint32_t value) {
    uint32_t zeros = ~value;
    if (!zeros) return 32;
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctz(zeros);
#else
    unsigned n = 0;
    while (!(zeros & 1)) { ++n; zeros >>= 1; }
    return n;
#endif
}

static int unpack_delta(const unsigned char *prior, unsigned char *target, size_t size,
                        const unsigned char *input, size_t length) {
    struct reader reader = {input + TABLE_BYTES, input + length, 0, 0};
    for (size_t at = 0; at < size; at += 4) {
        uint32_t previous = load_word(prior + at);
        unsigned k = input[(previous >> 23) & 255];
        if (reader.used < ESCAPE + 1) fill_bits(&reader);
        unsigned q = trailing_ones((uint32_t)reader.buffer);
        uint32_t prefix, value;
        if (q >= ESCAPE) {
            if (!read_bits(&reader, ESCAPE, &prefix) || !read_bits(&reader, 32, &value) ||
                (value >> k) < ESCAPE) return 0;
        } else {
            if (!read_bits(&reader, q + 1, &prefix) || !read_bits(&reader, k, &value) ||
                q > (UINT32_MAX >> k)) return 0;
            value |= (uint32_t)q << k;
        }
        uint32_t delta = (value >> 1) ^ (UINT32_C(0) - (value & 1));
        store_word(target + at, previous + delta);
    }
    return reader.next == reader.end && reader.used <= 7 && reader.buffer == 0;
}

static PyObject *pack(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *base, *target, *table;
    if (!PyArg_ParseTuple(args, "O!O!O!", &PyBytes_Type, &base, &PyBytes_Type, &target,
                         &PyBytes_Type, &table)) return NULL;
    Py_ssize_t size = PyBytes_GET_SIZE(base);
    if (!valid_size(size) || PyBytes_GET_SIZE(target) != size ||
        PyBytes_GET_SIZE(table) != TABLE_BYTES ||
        !valid_table((const unsigned char *)PyBytes_AS_STRING(table))) {
        PyErr_SetString(PyExc_ValueError, "invalid FP32 state length or Rice table");
        return NULL;
    }
    if (size <= TABLE_BYTES + 1) Py_RETURN_NONE;
    PyObject *packed = PyBytes_FromStringAndSize(NULL, size - 1);
    if (!packed) return NULL;
    size_t active;
    Py_BEGIN_ALLOW_THREADS
    active = pack_delta((const unsigned char *)PyBytes_AS_STRING(base),
                        (const unsigned char *)PyBytes_AS_STRING(target), (size_t)size,
                        (const unsigned char *)PyBytes_AS_STRING(table),
                        (unsigned char *)PyBytes_AS_STRING(packed), (size_t)(size - 1));
    Py_END_ALLOW_THREADS
    if (!active) {
        Py_DECREF(packed);
        Py_RETURN_NONE;
    }
    if (_PyBytes_Resize(&packed, (Py_ssize_t)active) < 0) return NULL;
    return packed;
}

static PyObject *unpack(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *base, *payload;
    if (!PyArg_ParseTuple(args, "O!O!", &PyBytes_Type, &base, &PyBytes_Type, &payload)) return NULL;
    Py_ssize_t size = PyBytes_GET_SIZE(base), length = PyBytes_GET_SIZE(payload);
    if (!valid_size(size) || length <= TABLE_BYTES || length >= size ||
        !valid_table((const unsigned char *)PyBytes_AS_STRING(payload))) {
        PyErr_SetString(PyExc_ValueError, "invalid FP32 state length or Rice frame");
        return NULL;
    }
    PyObject *result = PyBytes_FromStringAndSize(NULL, size);
    if (!result) return NULL;
    int valid;
    Py_BEGIN_ALLOW_THREADS
    valid = unpack_delta((const unsigned char *)PyBytes_AS_STRING(base),
                         (unsigned char *)PyBytes_AS_STRING(result), (size_t)size,
                         (const unsigned char *)PyBytes_AS_STRING(payload), (size_t)length);
    Py_END_ALLOW_THREADS
    if (!valid) {
        Py_DECREF(result);
        PyErr_SetString(PyExc_ValueError, "invalid Rice coding, padding or trailing data");
        return NULL;
    }
    return result;
}

static PyMethodDef methods[] = {
    {"encode", pack, METH_VARARGS, "Encode a bounded exact delta or return None if not shorter than raw."},
    {"decode", unpack, METH_VARARGS, "Restore the original FP32 word bytes from a bounded delta."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_exponent_rice",
    NULL,
    -1,
    methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__exponent_rice(void) { return PyModule_Create(&module); }
