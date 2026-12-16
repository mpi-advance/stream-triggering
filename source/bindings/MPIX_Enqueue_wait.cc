#include "abstract/queue.hpp"
#include "helpers.hpp"

extern "C" {

int MPIS_Enqueue_wait(MPIS_Queue queue, MPIS_Request* request, MPI_Status* status)
{
    MPIS_BINDING_ENTER
    using namespace Communication;
    Queue* the_queue = convert_queue(queue);

    std::shared_ptr<Request>* internal_request =
        convert_request_ptr(request, {Request::State::MATCHED, Request::State::ACTIVE});

    MPI_Status* out_status =
        (MPI_STATUS_IGNORE == status || nullptr == status) ? nullptr : status;
    the_queue->enqueue_wait(*internal_request, out_status);
    (*internal_request)->state = Request::State::MATCHED;

    MPIS_BINDING_EXIT
    return MPIS_SUCCESS;
}
}
