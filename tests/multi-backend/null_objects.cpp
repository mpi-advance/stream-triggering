#include "../common/checks.hpp"
#include "stream-triggering.h"

int main(int argc, char* argv[])
{
    Checks::init(&argc, &argv, 1);

    // Test queue
    MPIS_Queue my_queue = MPIS_QUEUE_NULL;
    EXPECT(MPI_SUCCESS == MPIS_Queue_free(&my_queue), "freeing MPIS_QUEUE_NULL failed");
    EXPECT(MPI_SUCCESS == MPIS_Queue_free(nullptr),
           "freeing a null queue pointer failed");
    EXPECT(MPIS_SUCCESS == MPIS_Queue_wait(&my_queue),
           "waiting on MPIS_QUEUE_NULL failed");
    EXPECT(MPIS_SUCCESS == MPIS_Queue_wait(nullptr),
           "waiting on a null queue pointer failed");
    int done = 0;
    MPIS_Queue_test(&my_queue, &done);
    EXPECT(1 == done, "MPIS_QUEUE_NULL tested as not done");
    done = 0;
    MPIS_Queue_test(nullptr, &done);
    EXPECT(1 == done, "a null queue pointer tested as not done");
    /* No requests named, so only the null queue can be rejected */
    EXPECT(Checks::throws([&] { MPIS_Enqueue_startall(MPIS_QUEUE_NULL, 0, nullptr); }),
           "starting on MPIS_QUEUE_NULL was accepted");
    EXPECT(Checks::throws([&] {
               MPIS_Enqueue_waitall(MPIS_QUEUE_NULL, 0, nullptr, MPI_STATUSES_IGNORE);
           }),
           "waiting on MPIS_QUEUE_NULL was accepted");

    // Test request
    MPIS_Request my_req = MPIS_REQUEST_NULL;
    EXPECT(MPI_SUCCESS == MPIS_Request_free(&my_req), "freeing MPIS_REQUEST_NULL failed");
    EXPECT(MPI_SUCCESS == MPIS_Request_free(nullptr),
           "freeing a null request pointer failed");

    /* A null request is never matched */
    int matched = -1;
    MPIS_Is_matched(&my_req, &matched);
    EXPECT(0 == matched, "MPIS_REQUEST_NULL reported as matched");
    matched = -1;
    MPIS_Is_matched(nullptr, &matched);
    EXPECT(0 == matched, "a null request pointer reported as matched");

    /* Matching before any queue exists is rejected, not a crash */
    MPIS_Request orig_req;
    MPIS_Send_init(nullptr, 0, MPI_INT, Checks::rank, 0, MPI_COMM_WORLD, MPI_INFO_NULL,
                   &orig_req);
    EXPECT(Checks::throws([&] {
               MPIS_Request matched;
               MPIS_Match(orig_req, &matched, MPI_INFO_NULL);
           }),
           "matching with no active queue was accepted");

    StreamType my_stream = Setup::create_stream();
    Setup::create_queue(&my_queue, &my_stream);

    /* A second queue is refused before it is built, leaving the first one active */
    MPIS_Queue second_queue = MPIS_QUEUE_NULL;
    EXPECT(Checks::throws([&] { Setup::create_queue(&second_queue, &my_stream); }),
           "creating a second active queue was accepted");
    EXPECT(MPIS_QUEUE_NULL == second_queue, "a refused queue was handed back");

    /* With a queue, using MPIS_REQUEST_NULL is rejected, not a crash */
    EXPECT(Checks::throws([&] {
               MPIS_Request matched;
               MPIS_Match(MPIS_REQUEST_NULL, &matched, MPI_INFO_NULL);
           }),
           "matching MPIS_REQUEST_NULL was accepted");
    EXPECT(Checks::throws([&] { MPIS_Enqueue_start(my_queue, &my_req); }),
           "starting MPIS_REQUEST_NULL was accepted");

    MPIS_Request_free(&orig_req);
    MPIS_Queue_free(&my_queue);

    return Checks::finish("null_objects");
}