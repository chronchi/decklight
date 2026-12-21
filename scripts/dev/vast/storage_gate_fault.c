/* Faults scoped to standalone acceptance processes and explicit fixture paths. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int ends_with(const char *path, const char *suffix) {
    size_t length = strlen(path), tail = strlen(suffix);
    return length >= tail && strcmp(path + length - tail, suffix) == 0;
}

static const char *read_path(const char *path, int flags) {
    const char *alternate = getenv("STORAGE_GATE_REDERIVED_GZIP");
    if (alternate && (flags & O_ACCMODE) == O_RDONLY &&
        strstr(path, "/journals/.verify-") && ends_with(path, ".match.json.gz"))
        return alternate;
    return path;
}

#define WRAP_OPEN(symbol)                                               \
int symbol(const char *path, int flags, ...) {                           \
    int (*next)(const char *, int, ...) = dlsym(RTLD_NEXT, #symbol);      \
    if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE) {           \
        va_list args;                                                   \
        va_start(args, flags);                                          \
        mode_t mode = va_arg(args, mode_t);                              \
        va_end(args);                                                   \
        return next(path, flags, mode);                                  \
    }                                                                   \
    return next(read_path(path, flags), flags);                          \
}
WRAP_OPEN(open)
WRAP_OPEN(open64)

int unlink(const char *path) {
    const char *target = getenv("STORAGE_GATE_UNLINK_FAILURE");
    if (target && strcmp(path, target) == 0) {
        errno = EACCES;
        return -1;
    }
    int (*next)(const char *) = dlsym(RTLD_NEXT, "unlink");
    return next(path);
}

#include <netdb.h>
#include <stdio.h>

/* Hold the real model resume at DNS, then fail it without contacting the network. */
int getaddrinfo(const char *node, const char *service, const struct addrinfo *hints,
                struct addrinfo **result) {
    const char *barrier = getenv("STORAGE_GATE_MODEL_BARRIER");
    if (barrier && node && strcmp(node, "huggingface.co") == 0) {
        char ready[4096], release[4096];
        if (snprintf(ready, sizeof(ready), "%s.ready", barrier) >= (int)sizeof(ready)
                || snprintf(release, sizeof(release), "%s.release", barrier) >= (int)sizeof(release))
            return EAI_FAIL;
        int fd = open(ready, O_WRONLY | O_CREAT, 0600);
        if (fd < 0)
            return EAI_FAIL;
        close(fd);
        for (int tick = 0; tick < 600 && access(release, F_OK) != 0; ++tick)
            usleep(100000);
        return EAI_NONAME;
    }
    int (*next)(const char *, const char *, const struct addrinfo *, struct addrinfo **)
        = dlsym(RTLD_NEXT, "getaddrinfo");
    return next(node, service, hints, result);
}
