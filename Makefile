CC      = gcc
MPICC   = mpicc
CFLAGS  = -O3 -Wall -Wextra -std=c11

all: sequential mpi_dispersion pthread_dispersion

sequential: sequential.c
	$(CC) $(CFLAGS) -o $@ $<

mpi_dispersion: mpi_dispersion.c
	$(MPICC) $(CFLAGS) -o $@ $<

pthread_dispersion: pthread_dispersion.c
	$(CC) $(CFLAGS) -pthread -o $@ $<

clean:
	rm -f sequential mpi_dispersion pthread_dispersion

.PHONY: all clean
