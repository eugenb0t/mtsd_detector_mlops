#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 2 || strncmp(argv[1], "http://", 7) != 0) return 2;
    const char *host = argv[1] + 7;
    const char *slash = strchr(host, '/');
    const char *colon = strchr(host, ':');
    if (!colon || (slash && colon > slash)) return 2;
    char address[64], path[512];
    size_t host_len = (size_t)(colon - host);
    if (host_len == 0 || host_len >= sizeof(address)) return 2;
    memcpy(address, host, host_len);
    address[host_len] = '\0';
    int port = atoi(colon + 1);
    if (port < 1 || port > 65535) return 2;
    snprintf(path, sizeof(path), "%s", slash ? slash : "/");

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 1;
    struct sockaddr_in endpoint = {0};
    endpoint.sin_family = AF_INET;
    endpoint.sin_port = htons((unsigned short)port);
    if (inet_pton(AF_INET, address, &endpoint.sin_addr) != 1 ||
        connect(fd, (struct sockaddr *)&endpoint, sizeof(endpoint)) != 0) {
        close(fd);
        return 1;
    }
    char request[1024];
    int len = snprintf(request, sizeof(request), "GET %s HTTP/1.0\r\nHost: %s\r\n\r\n", path, address);
    if (write(fd, request, (size_t)len) != len) { close(fd); return 1; }
    char response[64] = {0};
    ssize_t count = read(fd, response, sizeof(response) - 1);
    close(fd);
    return count > 0 && strstr(response, " 200 ") != NULL ? 0 : 1;
}
