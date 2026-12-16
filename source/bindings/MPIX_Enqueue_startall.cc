#include "abstract/queue.hpp"
#include "helpers.hpp"

extern "C" {

int MPIS_Enqueue_startall(MPIS_Queue queue, int len, MPIS_Request requests[])
{
    MPIS_BINDING_ENTER
    Queue*                                the_queue = convert_queue(queue);
    std::vector<std::shared_ptr<Request>> all_requests(len);

    Print::out("Enqueueing", len, "requests.");

    for (int i = 0; i < len; ++i)
    {
        all_requests[i] = *convert_request_ptr(&requests[i], {Request::State::MATCHED});
    }

    check_unique_requests(all_requests);

    the_queue->enqueue_startall(all_requests);
    for (auto& req : all_requests)
    {
        req->state = Request::State::ACTIVE;
    }

    MPIS_BINDING_EXIT
    return MPIS_SUCCESS;
}
}