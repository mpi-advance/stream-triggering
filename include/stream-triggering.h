#ifndef MPI_ADVANCE_STREAM_TRIGGERING_H
#define MPI_ADVANCE_STREAM_TRIGGERING_H

#include <stdint.h>

#include "mpi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef uintptr_t                   MPIS_Queue;
typedef struct MPIS_Request_struct* MPIS_Request;

/* Errors */
enum
{
    MPIS_SUCCESS               = 0,
    MPIS_NOT_READY             = -1,
    MPIS_INVALID_REQUEST_STATE = -2,
    MPIS_INVALID_QUEUE         = -3,
    MPIS_UNSUPPORTED_BEHAVIOR  = -4,
};

extern const uintptr_t    MPIS_QUEUE_NULL;
extern const MPIS_Request MPIS_REQUEST_NULL;

enum MPIS_Queue_type
{
    DEFAULT     = 0,
    THREAD      = 1,
    GPU_MEM_OPS = 3,
    CXI         = 4
};
typedef enum MPIS_Queue_type MPIS_Queue_type;

/* Queue Management */
int MPIS_Queue_free(MPIS_Queue*);
int MPIS_Queue_create(MPIS_Queue*, MPIS_Queue_type, MPI_Info, void*);
int MPIS_Queue_wait(MPIS_Queue*);
int MPIS_Queue_test(MPIS_Queue*, int*);

/* Push stuff to Queue */
int MPIS_Enqueue_startall(MPIS_Queue, int, MPIS_Request[]);
int MPIS_Enqueue_start(MPIS_Queue, MPIS_Request*);
int MPIS_Enqueue_wait(MPIS_Queue, MPIS_Request*, MPI_Status*);
int MPIS_Enqueue_waitall(MPIS_Queue, int, MPIS_Request[], MPI_Status[]);

/* New Matching Functions */
int MPIS_Match(MPIS_Request, MPIS_Request*, MPI_Info);
int MPIS_Matchall(int, MPIS_Request[], MPIS_Request[], MPI_Info);
int MPIS_Imatch(MPIS_Request, MPIS_Request*, MPI_Info, MPIS_Request*);
int MPIS_Imatchall(int, MPIS_Request[], MPIS_Request[], MPI_Info, MPIS_Request*);
int MPIS_Is_matched(MPIS_Request*, int*);

/*        Custom MPIS Override Functions         */
/* These have minimal, if any, new functionality */
int MPIS_Request_free(MPIS_Request*);
/* Custom helper function unique to this library only */
int MPIS_Request_freeall(int, MPIS_Request[]);
int MPIS_Wait(MPIS_Request*, MPI_Status*);
int MPIS_Waitall(int, MPIS_Request[], MPI_Status[]);

/* Overrided Communication Functions */
int MPIS_Barrier_init(MPI_Comm, MPI_Info, MPIS_Request*);
// int MPIS_Bcast_init();
int MPIS_Recv_init(void*, MPI_Count, MPI_Datatype, int, int, MPI_Comm, MPI_Info,
                   MPIS_Request*);
int MPIS_Send_init(const void*, MPI_Count, MPI_Datatype, int, int, MPI_Comm, MPI_Info,
                   MPIS_Request*);
int MPIS_Rsend_init(const void*, MPI_Count, MPI_Datatype, int, int, MPI_Comm, MPI_Info,
                    MPIS_Request*);
int MPIS_Allreduce_init(const void*, void*, MPI_Count, MPI_Datatype, MPI_Op, MPI_Comm,
                        MPI_Info, MPIS_Request*);

/* New GPU Memory Allocation functions (helper extensions unique to this library only) */
int MPIS_Alloc_mem(MPI_Aint, MPI_Info, void**);
int MPIS_Free_mem(void*);

#ifdef __cplusplus
}
#endif
#endif