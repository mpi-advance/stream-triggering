#define USE_STREAM_TRIGGERING  // For the header to compile with stream triggering stuff
#include "benchmark.hpp"

int main(int argc, char* argv[])
{
    // Includes creating queue.
    Benchmark::init_benchmark<true, true>(&argc, &argv);

#define SEND_REQ (Benchmark::rank ^ 1)
#define RECV_REQ (Benchmark::rank & 1)

    // Make requests
    MPIS_Request my_reqs[2];
    MPIS_Request my_other_reqs[2];
    int          offset = sizeof(int) * Benchmark::BUFFER_SIZE;
    if (0 == Benchmark::rank)
    {
        MPIS_Rsend_init(Benchmark::send_buffer, Benchmark::BUFFER_SIZE, MPI_INT, 1, 0,
                        MPI_COMM_WORLD, Benchmark::mem_info, &my_reqs[SEND_REQ]);
        MPIS_Recv_init(Benchmark::recv_buffer, Benchmark::BUFFER_SIZE, MPI_INT, 1, 0,
                       MPI_COMM_WORLD, Benchmark::mem_info, &my_reqs[RECV_REQ]);
        MPIS_Rsend_init((char*)Benchmark::send_buffer + offset, Benchmark::BUFFER_SIZE,
                        MPI_INT, 1, 0, MPI_COMM_WORLD, Benchmark::mem_info,
                        &my_other_reqs[SEND_REQ]);
        MPIS_Recv_init((char*)Benchmark::recv_buffer + offset, Benchmark::BUFFER_SIZE,
                       MPI_INT, 1, 0, MPI_COMM_WORLD, Benchmark::mem_info,
                       &my_other_reqs[RECV_REQ]);
    }
    else
    {
        MPIS_Recv_init(Benchmark::recv_buffer, Benchmark::BUFFER_SIZE, MPI_INT, 0, 0,
                       MPI_COMM_WORLD, Benchmark::mem_info, &my_reqs[RECV_REQ]);
        MPIS_Rsend_init(Benchmark::send_buffer, Benchmark::BUFFER_SIZE, MPI_INT, 0, 0,
                        MPI_COMM_WORLD, Benchmark::mem_info, &my_reqs[SEND_REQ]);
        MPIS_Recv_init((char*)Benchmark::recv_buffer + offset, Benchmark::BUFFER_SIZE,
                       MPI_INT, 0, 0, MPI_COMM_WORLD, Benchmark::mem_info,
                       &my_other_reqs[RECV_REQ]);
        MPIS_Rsend_init((char*)Benchmark::send_buffer + offset, Benchmark::BUFFER_SIZE,
                        MPI_INT, 0, 0, MPI_COMM_WORLD, Benchmark::mem_info,
                        &my_other_reqs[SEND_REQ]);
    }

    Common::match_in_place(2, my_reqs);
    Common::match_in_place(2, my_other_reqs);

    auto do_cycles = [&](int num_cycles) {
        using namespace Benchmark;
        MPIS_Request* active_request_ptr   = my_reqs;
        MPIS_Request* inactive_request_ptr = my_other_reqs;
        for (int i = 0; i < num_cycles; i++)
        {
#ifdef THREAD_BACKEND
            MPIS_Queue_wait(&my_queue);
            device_sync();
#endif
            if (0 == rank)
            {
                // Ping, then wait for the pong
                MPIS_Enqueue_startall(my_queue, 2, active_request_ptr);
                MPIS_Enqueue_waitall(my_queue, 2, active_request_ptr, MPI_STATUSES_IGNORE);
            }
            else
            {
                // Pong only once the ping has arrived
                MPIS_Enqueue_start(my_queue, &active_request_ptr[RECV_REQ]);
                MPIS_Enqueue_wait(my_queue, &active_request_ptr[RECV_REQ], MPI_STATUS_IGNORE);
                MPIS_Enqueue_start(my_queue, &active_request_ptr[SEND_REQ]);
                MPIS_Enqueue_wait(my_queue, &active_request_ptr[SEND_REQ], MPI_STATUS_IGNORE);
            }

            MPIS_Request* temp_reqs = active_request_ptr;
            active_request_ptr      = inactive_request_ptr;
            inactive_request_ptr    = temp_reqs;
        }

        MPIS_Queue_wait(&my_queue);
    };

    Benchmark::run_experiment(do_cycles, true, false);

    // Cleanup
    MPIS_Request_freeall(2, my_reqs);
    MPIS_Request_freeall(2, my_other_reqs);
    Benchmark::cleanup();
    MPI_Finalize();

    return 0;
}