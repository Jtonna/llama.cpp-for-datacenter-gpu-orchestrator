// Test-only LD_PRELOAD library for the Potluck loader race test (potluck_tests.py, case loader-race-no-mmap).
// It sleeps after every seek on a FILE stream, so a seek and the read after it are far apart in time. Then a loader
// that seeks and reads a shared file handle without one lock around both reads the wrong bytes on almost every load;
// a correct loader is only slower. POTLUCK_SEEK_STALL_US sets the sleep (default 2000 us).
#undef _FILE_OFFSET_BITS
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <time.h>

static void stall(void) {
    static long us = -1;
    if (us < 0) {
        const char * env = getenv("POTLUCK_SEEK_STALL_US");
        us = env ? atol(env) : 2000;
        fprintf(stderr, "potluck-seek-stall: active, %ld us after each seek\n", us);
    }
    if (us > 0) {
        struct timespec ts = { us / 1000000, (us % 1000000) * 1000 };
        nanosleep(&ts, NULL);
    }
}

int fseek(FILE * f, long off, int whence) {
    static int (*real)(FILE *, long, int);
    if (!real) {
        real = (int (*)(FILE *, long, int)) dlsym(RTLD_NEXT, "fseek");
    }
    int r = real(f, off, whence);
    stall();
    return r;
}

int fseeko(FILE * f, off_t off, int whence) {
    static int (*real)(FILE *, off_t, int);
    if (!real) {
        real = (int (*)(FILE *, off_t, int)) dlsym(RTLD_NEXT, "fseeko");
    }
    int r = real(f, off, whence);
    stall();
    return r;
}

int fseeko64(FILE * f, off64_t off, int whence) {
    static int (*real)(FILE *, off64_t, int);
    if (!real) {
        real = (int (*)(FILE *, off64_t, int)) dlsym(RTLD_NEXT, "fseeko64");
    }
    int r = real(f, off, whence);
    stall();
    return r;
}
