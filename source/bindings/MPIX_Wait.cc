#include "abstract/queue.hpp"
#include "helpers.hpp"

extern "C" {

int MPIS_Wait(MPIS_Request* request, MPI_Status* status)
{
    MPIS_BINDING_ENTER

    using namespace Communication;

    /* Early exit */
    if (is_null_request(request))
    {
        return MPIS_SUCCESS;
    }

    Queue* the_queue = get_active_queue();

    /* Can only wait on "match" requests ATM; TODO: Give the user a status object back*/
    std::vector<std::shared_ptr<Request>>* matching = convert_match_request(*request);
    the_queue->finalize_match(*matching);

    /* Delete the match's Request list and the allocated MPIS_Request object */
    delete matching;
    delete *request;
    /* Set it back to null */
    *request = MPIS_REQUEST_NULL;

    MPIS_BINDING_EXIT
    return MPIS_SUCCESS;
}
}