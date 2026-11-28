/**
 *  @file test/basic/transactional_ram_index.cpp
 *  @author Maksim Tiushev
 *  @date November 28, 2026
 *  @brief Exercise allocation failure, rollback and read views of the transactional RAM graph.
 */
#include <cstddef> // std::size_t
#include <cstdlib> // std::malloc, std::free

#include <algorithm>   // std::equal
#include <array>       // std::array
#include <barrier>     // std::barrier
#include <new>         // std::bad_alloc
#include <optional>    // std::optional
#include <functional>  // std::ref
#include <stdexcept>   // std::runtime_error
#include <thread>      // std::jthread
#include <type_traits> // std::is_assignable_v
#include <utility>     // std::exchange, std::move
#include <vector>      // std::vector

#include "usearch/basic/transactional_ram_index.hpp"

namespace unum::usearch::test::basic {
using namespace unum::usearch::basic;

void expect(bool is_true, char const* message) {
    if (!is_true) throw std::runtime_error(message);
}

struct memory_owner_t {
    std::size_t allocations = 0;
    std::size_t refuse_at = 0;
    std::size_t bytes = 0;
};

template <typename element_type_>
struct owner_allocator {
    using value_type = element_type_;
    memory_owner_t* owner = nullptr;

    explicit owner_allocator(memory_owner_t& memory) noexcept : owner(&memory) {}

    template <typename other_type_>
    owner_allocator(owner_allocator<other_type_> other) noexcept : owner(other.owner) {}

    value_type* allocate(std::size_t count) noexcept {
        if (++owner->allocations == owner->refuse_at) return nullptr;
        auto* elements = static_cast<value_type*>(std::malloc(count * sizeof(value_type)));
        if (elements) owner->bytes += count * sizeof(value_type);
        return elements;
    }

    void deallocate(value_type* elements, std::size_t count) noexcept {
        expect(owner->bytes >= count * sizeof(value_type), "Owner released foreign memory");
        owner->bytes -= count * sizeof(value_type);
        std::free(elements);
    }
};

struct borrowed_value_t {
    float const* coordinate = nullptr;

    borrowed_value_t() noexcept = default;
    explicit borrowed_value_t(float const& value) noexcept : coordinate(&value) {}
    borrowed_value_t(borrowed_value_t const&) = delete;

    borrowed_value_t& operator=(borrowed_value_t&& other) noexcept {
        coordinate = std::exchange(other.coordinate, nullptr);
        return *this;
    }
};

using allocator_t = owner_allocator<utilities::byte_t>;
using graph_t = transactional_ram_index<borrowed_value_t, utilities::u64_t, utilities::u32_t, double, allocator_t>;
using utilities::continuation_t;
using utilities::status_t;

struct metric_t {
    using is_transparent = void;
    float query = 0;
    std::array<float const*, 3> candidates {};
    std::size_t staged = 0;
    std::size_t evaluated = 0;

    void reset(float value) noexcept { query = value; }
    void reset(borrowed_value_t const& value) noexcept { reset(*value.coordinate); }

    metric_staging_t push(borrowed_value_t const& value) noexcept {
        if (staged == candidates.size()) return metric_staging_t::refused_k;
        candidates[staged++] = value.coordinate;
        return metric_staging_t::staged_k;
    }

    void drain(std::span<double> distances, double) noexcept {
        expect(distances.size() == staged, "Metric received a partial staging buffer");
        for (std::size_t position = 0; position != staged; ++position) {
            double const delta = static_cast<double>(query) - *candidates[position];
            distances[position] = delta * delta;
        }
        evaluated += staged;
        staged = 0;
    }
};

struct graph_node_t {
    graph_t::key_t key;
    float const* coordinate;
    std::vector<graph_t::node_id_t> neighbors;

    bool operator==(graph_node_t const&) const noexcept = default;
};

std::vector<graph_node_t> capture(graph_t::snapshot_t const& view) {
    std::vector<graph_node_t> graph;
    for (graph_t::node_id_t id = 0; id != view.size(); ++id) {
        auto const [row, status] = view.at(id);
        expect(status == status_t::success_k, "Published slot is missing");
        graph.push_back({*row.key, row.value->coordinate, {row.neighbors.begin(), row.neighbors.end()}});
    }
    return graph;
}

void fill(graph_t& graph, std::span<float> coordinates, metric_t& metric, graph_t::traversal_context_t& context) {
    for (std::size_t position = 0; position != coordinates.size(); ++position) {
        coordinates[position] = static_cast<float>(position);
        borrowed_value_t value {coordinates[position]};
        auto const [id, status] = graph.insert(100 + position, std::move(value), metric, context);
        expect(status == status_t::success_k && id == position && !value.coordinate, "Insertion failed");
    }
}

void check_heap_routing() {
    memory_owner_t graph_owner, scratch_owner;
    std::array<float, 128> coordinates {};
    graph_t graph {allocator_t {graph_owner}, {8}};
    graph_t::traversal_context_t build {42, allocator_t {scratch_owner}};
    metric_t build_metric;
    fill(graph, coordinates, build_metric, build);
    auto const view = graph.snapshot();

    struct recorded_predicate_t {
        bool filter;
        std::array<graph_t::node_id_t, 128> candidates {};
        std::size_t size = 0;

        bool operator()(graph_t::node_id_t id, graph_t::key_t key, borrowed_value_t const&) noexcept {
            expect(size < candidates.size(), "The walk scored a slot more than once");
            candidates[size++] = id;
            return !filter || key % 3 != 0;
        }
    };

    for (bool filter : {false, true})
        for (std::size_t breadth : {1, 7, 19, 31, 71, 8192}) {
            graph_t::traversal_context_t sorted {42, allocator_t {scratch_owner}};
            graph_t::traversal_context_t heap {42, allocator_t {scratch_owner}};
            metric_t sorted_metric, heap_metric;
            recorded_predicate_t sorted_predicate {filter}, heap_predicate {filter};
            std::size_t const wanted = breadth == 1 ? 1 : 7;
            // A half-integer query has equal scores on opposite sides, including at the output boundary.
            expect(view.search(59.5f, wanted, sorted_metric, sorted, {breadth}, std::ref(sorted_predicate)) ==
                           status_t::success_k &&
                       view.search(59.5f, wanted, heap_metric, heap, {breadth, {}, true}, std::ref(heap_predicate)) ==
                           status_t::success_k,
                   "One of the routing implementations failed");
            expect(sorted.results.capacity() < 8192 && heap.results.capacity() < 8192,
                   "A wide query reserved more candidates than the snapshot can supply");
            expect(sorted_predicate.size == heap_predicate.size &&
                       std::equal(sorted_predicate.candidates.begin(),
                                  sorted_predicate.candidates.begin() + sorted_predicate.size,
                                  heap_predicate.candidates.begin()),
                   "The routing heap changed the sequence of candidates scored");
            expect(sorted_metric.evaluated == heap_metric.evaluated &&
                       sorted.telemetry.visited_members == heap.telemetry.visited_members &&
                       sorted.telemetry.restarts == heap.telemetry.restarts,
                   "The routing heap changed the traversal work");
            expect(std::equal(sorted.results.begin(), sorted.results.end(), heap.results.begin(), heap.results.end(),
                              [](auto const& a, auto const& b) {
                                  return a.node_id == b.node_id && a.distance == b.distance;
                              }),
                   "The routing heap changed the sorted matches");
        }
}

void check_snapshot_and_restore() {
    memory_owner_t graph_owner, scratch_owner;
    std::array<float, 80> coordinates {};
    float replacement = 140;
    {
        graph_t graph {allocator_t {graph_owner}, {4, 80}};
        graph_t::traversal_context_t context {42, allocator_t {scratch_owner}};
        metric_t metric;
        fill(graph, coordinates, metric, context);
        std::size_t const allocated = graph_owner.allocations;
        auto before = graph.snapshot();
        auto copy = before;
        expect(graph_owner.allocations == allocated, "Snapshot copied or allocated rows");
        auto original = capture(before);
        borrowed_value_t refused {replacement};
        auto const [missing, insert_status] = graph.insert(900, std::move(refused), metric, context);
        expect(insert_status == status_t::overflow_k && missing == graph_t::missing_k && refused.coordinate,
               "Graph did not enforce its node limit");

        for (graph_t::key_t key = 900; key != 907; ++key) {
            borrowed_value_t value {replacement};
            expect(graph.replace(31, key, std::move(value), metric, context) == status_t::success_k &&
                       !value.coordinate && graph.size() == original.size(),
                   "Slot replacement grew the graph or left the payload unconsumed");
        }
        auto latest = graph.snapshot();
        auto const [updated, status] = latest.at(31);
        expect(status == status_t::success_k && *updated.key == 906 && updated.value->coordinate == &replacement,
               "Replacement did not publish the key and borrowed payload");
        for (auto const& row : capture(latest))
            for (std::size_t first = 0; first != row.neighbors.size(); ++first)
                for (std::size_t second = first + 1; second != row.neighbors.size(); ++second)
                    expect(row.neighbors[first] != row.neighbors[second], "Repeated replacement duplicated an edge");
        expect(capture(before) == original && capture(copy) == original, "Writer changed an existing snapshot");
        auto const calls = graph_owner.allocations;
        expect(graph.restore(before) == status_t::success_k && graph_owner.allocations == calls,
               "Restoring a savepoint allocated");
        expect(capture(graph.snapshot()) == original && *updated.key == 906,
               "Restoring a savepoint changed a retained later snapshot");

        graph_t other {allocator_t {graph_owner}, {4, 80}};
        expect(other.restore(before) == status_t::config_mismatch_k && other.size() == 0,
               "A savepoint rewound a different index");
    }
    expect(!graph_owner.bytes && !scratch_owner.bytes, "Graph or scratch storage leaked");
}

void check_savepoint_owner_lifetime() {
    memory_owner_t old_owner, new_owner, scratch_owner;
    std::array<float, 1> coordinates {};
    graph_t::traversal_context_t scratch {42, allocator_t {scratch_owner}};
    metric_t metric;
    std::optional<graph_t> graph {std::in_place, allocator_t {old_owner}, graph_t::config_t {4, 1}};
    auto empty_savepoint = graph->snapshot();
    fill(*graph, coordinates, metric, scratch);
    auto populated_savepoint = graph->snapshot();
    graph.reset();
    graph.emplace(allocator_t {new_owner}, graph_t::config_t {4, 0});

    expect(graph->restore(empty_savepoint) == status_t::config_mismatch_k &&
               graph->restore(populated_savepoint) == status_t::config_mismatch_k,
           "A new graph accepted a savepoint from a previous owner at the same address");
    expect(graph->size() == 0 && graph->get_allocator().owner == &new_owner,
           "A foreign savepoint changed the graph or its allocator");
    borrowed_value_t value {coordinates.front()};
    auto const [node, status] = graph->insert(100, std::move(value), metric, scratch);
    expect(status == status_t::overflow_k && node == graph_t::missing_k && value.coordinate,
           "A foreign savepoint changed the new graph's slot limit");
}

void check_predicate_keeps_snapshot_immutable() {
    memory_owner_t graph_owner, scratch_owner;
    std::array<float, 8> coordinates {};
    float replacement = 100;
    graph_t graph {allocator_t {graph_owner}, {4}};
    graph_t::traversal_context_t scratch {42, allocator_t {scratch_owner}};
    metric_t metric;
    fill(graph, coordinates, metric, scratch);
    auto const queried = graph.snapshot();
    auto const retained = graph.snapshot();
    auto const original = capture(retained);

    auto const predicate = [&replacement](graph_t::node_id_t, auto& key, auto& payload) noexcept {
        if constexpr (std::is_assignable_v<decltype(key), graph_t::key_t>) key = 999;
        if constexpr (std::is_assignable_v<decltype((payload.coordinate)), float const*>)
            payload.coordinate = &replacement;
        return true;
    };

    expect(queried.search(0.f, 2, metric, scratch, {}, predicate) == status_t::success_k &&
               scratch.results.size() == 2 && capture(retained) == original,
           "Approximate search let its predicate change a retained snapshot");
    expect(queried.scan(0.f, 2, metric, scratch, {}, predicate) == status_t::success_k && scratch.results.size() == 2 &&
               capture(retained) == original,
           "Exact scan let its predicate change a retained snapshot");
}

struct allocating_value_t : borrowed_value_t {
    using allocator_type = allocator_t;
    using borrowed_value_t::borrowed_value_t;

    allocating_value_t() noexcept = default;

    explicit allocating_value_t(allocator_t allocator) {
        auto* storage = allocator.allocate(1);
        if (!storage) throw std::bad_alloc {};
        allocator.deallocate(storage, 1);
    }
};

void check_payload_constructor_failure() {
    using owning_graph_t =
        transactional_ram_index<allocating_value_t, utilities::u64_t, utilities::u32_t, double, allocator_t>;
    memory_owner_t graph_owner, scratch_owner;
    float first = 1, next = 2;
    {
        owning_graph_t graph {allocator_t {graph_owner}, {4}};
        owning_graph_t::traversal_context_t scratch {42, allocator_t {scratch_owner}};
        metric_t metric;
        auto const [first_slot, first_status] = graph.insert(100, allocating_value_t {first}, metric, scratch);
        expect(first_status == status_t::success_k && first_slot == 0, "Seed insertion failed");

        // The first allocation places the entry. The next happens inside the payload constructor.
        graph_owner.refuse_at = graph_owner.allocations + 2;
        std::size_t const original_bytes = graph_owner.bytes;
        allocating_value_t value {next};
        auto const [missing, failed_status] = graph.insert(101, std::move(value), metric, scratch);
        expect(failed_status == status_t::bad_alloc_k && missing == owning_graph_t::missing_k && graph.size() == 1 &&
                   value.coordinate == &next && graph_owner.bytes == original_bytes,
               "A failed payload constructor consumed the input, published a row or leaked the entry");

        auto const [slot, retry_status] = graph.insert(101, std::move(value), metric, scratch);
        expect(retry_status == status_t::success_k && slot == 1 && !value.coordinate,
               "The graph could not retry after the payload constructor failed");
    }
    expect(!graph_owner.bytes && !scratch_owner.bytes, "The allocator leaked after the retry");
}

void check_failures() {
    float appended = 50;
    std::size_t failed_writes = 0;
    for (std::size_t attempt = 1;; ++attempt) {
        memory_owner_t graph_owner, scratch_owner;
        bool appended_ok = false;
        {
            std::array<float, 32> coordinates {};
            graph_t graph {allocator_t {graph_owner}, {4}};
            graph_t::traversal_context_t context {42, allocator_t {scratch_owner}};
            metric_t metric;
            fill(graph, coordinates, metric, context);
            auto before = graph.snapshot();
            auto original = capture(before);
            std::size_t const bytes = graph_owner.bytes;

            graph_owner.refuse_at = graph_owner.allocations + attempt;
            borrowed_value_t value {appended};
            auto const [node, status] = graph.insert(900, std::move(value), metric, context);
            appended_ok = status == status_t::success_k;
            if (appended_ok) {
                expect(node == 32 && !value.coordinate && graph.size() == 33, "Retry did not append at the next slot");
                expect(graph.restore(before) == status_t::success_k, "Append could not be rolled back");
            }
            else {
                ++failed_writes;
                expect(status == status_t::bad_alloc_k && node == graph_t::missing_k && value.coordinate == &appended,
                       "Failed insertion consumed its payload or reported a partial slot");
            }
            expect(capture(graph.snapshot()) == original && graph_owner.bytes == bytes,
                   "An allocation failure or restore left edited rows or retained memory");
        }
        expect(!graph_owner.bytes && !scratch_owner.bytes, "A failed mutation leaked storage");
        if (appended_ok) break;
    }
    expect(failed_writes > 5, "Allocation sweep did not reach directory growth and reverse links");
}

void check_cancellation() {
    std::array<float, 48> coordinates {};
    float replacement = 17.5f;
    memory_owner_t graph_owner, scratch_owner, refused_owner;
    graph_t graph {allocator_t {graph_owner}, {4}};
    graph_t::traversal_context_t context {42, allocator_t {scratch_owner}};
    metric_t metric;
    fill(graph, coordinates, metric, context);
    auto before = graph.snapshot();
    auto original = capture(before);

    std::size_t polls = 0;
    graph_t::cancellation_t budget {
        [](void* context) noexcept {
            auto& count = *static_cast<std::size_t*>(context);
            return ++count >= 5 ? continuation_t::cancel_k : continuation_t::continue_k;
        },
        &polls,
    };
    auto const predicate = [](graph_t::node_id_t, graph_t::key_t key, borrowed_value_t const&) noexcept {
        return key % 2 == 0;
    };
    expect(before.search(11.f, 4, metric, context, {8, budget}, predicate) == status_t::cancelled_k &&
               context.results.empty() && !metric.staged,
           "Approximate cancellation exposed partial results or left metrics staged");
    polls = 0;
    expect(before.search(11.f, 4, metric, context, {8, budget, true}, predicate) == status_t::cancelled_k &&
               context.results.empty() && !metric.staged,
           "Heap routing cancellation exposed partial results or left metrics staged");
    polls = 0;
    expect(before.scan(11.f, 4, metric, context, budget, predicate) == status_t::cancelled_k &&
               context.results.empty() && !metric.staged,
           "Exact cancellation exposed partial results or left metrics staged");
    expect(
        before.search(11.f, 4, metric, context, {8}, predicate) == status_t::success_k && context.results.size() == 4,
        "The context could not retry a filtered search after cancellation");
    for (auto const& match : context.results) {
        auto const [row, status] = before.at(match.node_id);
        expect(status == status_t::success_k && *row.key % 2 == 0, "Rejected node reached the filtered results");
    }

    struct late_stop_t {
        memory_owner_t const& memory;
        std::size_t threshold;
    } late {graph_owner, graph_owner.allocations + 6};
    graph_t::cancellation_t late_budget {
        [](void* context) noexcept {
            auto const& stop = *static_cast<late_stop_t*>(context);
            return stop.memory.allocations >= stop.threshold ? continuation_t::cancel_k : continuation_t::continue_k;
        },
        &late,
    };
    borrowed_value_t new_value {replacement};
    auto const graph_bytes = graph_owner.bytes;
    auto const gate = graph.replace(2, 900, std::move(new_value), metric, context, {12, late_budget});
    expect(gate == status_t::cancelled_k && graph_owner.allocations >= late.threshold &&
               new_value.coordinate == &replacement && graph_owner.bytes == graph_bytes &&
               capture(graph.snapshot()) == original,
           "Cancellation after staging changed a published row or consumed the new value");

    graph_t::traversal_context_t refused_scratch {42, allocator_t {refused_owner}};
    refused_owner.refuse_at = 1;
    expect(graph.replace(2, 901, std::move(new_value), metric, refused_scratch) == status_t::bad_alloc_k &&
               capture(graph.snapshot()) == original && new_value.coordinate == &replacement,
           "Scratch allocation failure changed the graph");
}

void check_append_batch() {
    memory_owner_t graph_owner, writer_scratch;
    std::array<float, 40> coordinates {};
    std::array<float, 8> appended {4.5f, 6.5f, 8.5f, 10.5f, 12.5f, 14.5f, 16.5f, 18.5f};
    graph_t graph {allocator_t {graph_owner}, {4, 48}};
    graph_t::traversal_context_t scratch {42, allocator_t {writer_scratch}};
    metric_t metric;
    fill(graph, coordinates, metric, scratch);
    auto const before = graph.snapshot();
    auto const original = capture(before);

    std::array<borrowed_value_t, appended.size()> values;
    std::array<graph_t::append_t, appended.size()> batch;
    std::array<std::array<graph_t::node_id_t, 4>, appended.size()> neighbors;
    for (std::size_t i = 0; i != batch.size(); ++i) {
        values[i] = borrowed_value_t {appended[i]};
        batch[i] = {200 + i, &values[i], {}};
    }
    auto plan = [&](std::size_t start) {
        memory_owner_t scratch_owner;
        graph_t::traversal_context_t context {42, allocator_t {scratch_owner}};
        metric_t local_metric;
        for (std::size_t i = start; i < batch.size(); i += 2) {
            auto const [count, status] = graph_t::plan_append(
                before, values[i], std::span(batch).first(i), neighbors[i], local_metric, context);
            expect(status == status_t::success_k && count != 0, "Concurrent planning failed");
            batch[i].neighbors = std::span(neighbors[i]).first(count);
        }
    };
    {
        std::jthread left {plan, 0}, right {plan, 1};
    }

    float replacement = 55;
    borrowed_value_t different {replacement};
    expect(graph.replace(0, 555, std::move(different), metric, scratch) == status_t::success_k,
           "Could not simulate a write between planning and publication");
    expect(graph.append_batch(before, batch, metric, scratch) == status_t::contended_k,
           "A stale planner overwrote a concurrent write");
    expect(graph.restore(before) == status_t::success_k, "Could not restore the base");
    auto verify_failure = [&] {
        expect(capture(graph.snapshot()) == original, "Failed batch changed the graph");
        for (std::size_t i = 0; i != batch.size(); ++i)
            expect(values[i].coordinate == &appended[i], "Failed batch consumed a payload");
    };
    verify_failure();

    auto const bytes = graph_owner.bytes;
    bool succeeded = false;
    for (std::size_t nth = 1; nth != 512; ++nth) {
        graph_owner.refuse_at = graph_owner.allocations + nth;
        auto const status = graph.append_batch(before, batch, metric, scratch);
        graph_owner.refuse_at = 0;
        if (status == status_t::success_k) {
            succeeded = true;
            break;
        }
        expect(status == status_t::bad_alloc_k && graph_owner.bytes == bytes, "Allocation failure leaked staged rows");
        verify_failure();
    }
    expect(succeeded, "Allocation sweep did not reach a successful append");
    auto const after = graph.snapshot();
    expect(after.size() == 48 && capture(before) == original, "Batch changed a pinned snapshot");
    auto const calls = graph_owner.allocations;
    expect(graph.restore(before) == status_t::success_k && graph_owner.allocations == calls &&
               after.size() == 48 && graph.size() == 40,
           "Restoring the pre-batch snapshot allocated or changed a later snapshot");

    for (std::size_t i = 0; i != batch.size(); ++i) values[i] = borrowed_value_t {appended[i]};
    struct late_stop_t {
        memory_owner_t const& owner;
        std::size_t threshold;
    } stop {graph_owner, graph_owner.allocations + 12};
    auto const cancel = +[](void* arg) noexcept {
        auto const& stop = *static_cast<late_stop_t const*>(arg);
        return stop.owner.allocations >= stop.threshold ? continuation_t::cancel_k : continuation_t::continue_k;
    };
    expect(graph.append_batch(before, batch, metric, scratch, {0, {cancel, &stop}}) == status_t::cancelled_k &&
               graph_owner.allocations >= stop.threshold,
           "Batch did not stop after staging graph changes");
    verify_failure();

    auto const count_work = +[](void* arg) noexcept {
        ++*static_cast<std::size_t*>(arg);
        return continuation_t::continue_k;
    };
    std::size_t serial_work = 0, writer_work = 0;
    expect(graph.append_batch(before, batch, metric, scratch, {0, {count_work, &serial_work}}) == status_t::success_k,
           "Serial reference failed");
    expect(graph.restore(before) == status_t::success_k, "Could not restore the batch base");
    for (std::size_t i = 0; i != batch.size(); ++i) values[i] = borrowed_value_t {appended[i]};

    auto refusing = [&](std::size_t, auto const& plan_group) {
        memory_owner_t exhausted {0, 1};
        graph_t::traversal_context_t local {0, allocator_t {exhausted}};
        return plan_group(0, metric, local, {});
    };
    expect(graph.append_batch(before, batch, metric, scratch, {}, refusing) == status_t::bad_alloc_k,
           "Worker allocation failure escaped");
    verify_failure();

    auto writer_changed = [&](std::size_t count, auto const& plan_group) {
        for (std::size_t i = 0; i != count; ++i)
            if (auto const status = plan_group(i, metric, scratch, {}); failed(status)) return status;
        borrowed_value_t changed {replacement};
        return graph.replace(0, 555, std::move(changed), metric, scratch);
    };
    expect(graph.append_batch(before, batch, metric, scratch, {}, writer_changed) == status_t::contended_k,
           "Reverse planner published a stale root");
    expect(*graph.snapshot().at(0).value.key == 555, "Reverse planner lost a concurrent update");
    expect(graph.restore(before) == status_t::success_k, "Could not restore after contention");
    verify_failure();

    std::array<std::size_t, 2> work {};
    auto execute = [&](std::size_t size, auto const& plan_group) {
        std::array<status_t, 2> status {status_t::success_k, status_t::success_k};
        auto lane = [&](std::size_t id) {
            memory_owner_t owner;
            graph_t::traversal_context_t local {0, allocator_t {owner}};
            metric_t lane_metric;
            for (std::size_t i = id; i < size; i += 2) {
                status[id] = plan_group(i, lane_metric, local, {count_work, &work[id]});
                if (failed(status[id])) break;
            }
        };
        {
            std::jthread left {lane, 0}, right {lane, 1};
        }
        return failed(status[0]) ? status[0] : status[1];
    };
    // Refuse each allocation of the writer's reverse-group and result buffers in turn.
    auto stop_at_dispatch = [](std::size_t, auto const&) { return status_t::cancelled_k; };
    bool reached_dispatch = false;
    for (std::size_t nth = 1; nth != 512; ++nth) {
        writer_scratch.refuse_at = writer_scratch.allocations + nth;
        auto status = graph.append_batch(before, batch, metric, scratch, {}, stop_at_dispatch);
        writer_scratch.refuse_at = 0;
        verify_failure();
        if (status == status_t::cancelled_k) {
            reached_dispatch = true;
            break;
        }
        expect(status == status_t::bad_alloc_k, "Reverse buffer exhaustion did not abort");
    }
    expect(reached_dispatch, "Reverse buffer allocation sweep did not reach dispatch");

    bool joined = false;
    auto stopped_after_join = +[](void* context) noexcept {
        return *static_cast<bool*>(context) ? continuation_t::cancel_k : continuation_t::continue_k;
    };
    auto stop_after_groups = [&](std::size_t count, auto const& plan_group) {
        auto status = execute(count, plan_group);
        joined = true;
        return status;
    };
    expect(graph.append_batch(before, batch, metric, scratch, {0, {stopped_after_join, &joined}},
                              stop_after_groups) == status_t::cancelled_k,
           "The writer published after cancellation at the join");
    verify_failure();
    work = {};
    expect(graph.append_batch(before, batch, metric, scratch, {0, {count_work, &writer_work}}, execute) ==
               status_t::success_k, "Parallel reverse planning failed");
    expect(capture(graph.snapshot()) == capture(after), "Parallel reverse planning changed topology");
    expect(writer_work + work[0] + work[1] == serial_work, "Parallel reverse planning changed work");
    expect(capture(before) == original, "Parallel reverse planning changed the pinned graph");
}

void check_parallel_reader() {
    std::array<float, 48> coordinates {};
    float replacement = 500;
    memory_owner_t graph_owner, writer_scratch, reader_scratch;
    {
        std::optional<graph_t> owner {std::in_place, allocator_t {graph_owner}, graph_t::config_t {4}};
        graph_t& graph = *owner;
        graph_t::traversal_context_t context {42, allocator_t {writer_scratch}};
        metric_t metric;
        fill(graph, coordinates, metric, context);
        auto const view = graph.snapshot();
        std::barrier start {2};
        std::jthread thread {[&] {
            graph_t::traversal_context_t scratch {43, allocator_t {reader_scratch}};
            metric_t search_metric;
            start.arrive_and_wait();
            for (unsigned attempt = 0; attempt != 50; ++attempt) {
                expect(view.scan(10.f, 1, search_metric, scratch) == status_t::success_k &&
                           scratch.results.size() == 1 && scratch.results[0].node_id == 10,
                       "Immutable reader observed a concurrent replacement");
                expect(
                    view.search(10.f, 4, search_metric, scratch) == status_t::success_k && scratch.results.size() == 4,
                    "An immutable approximate walk could not traverse shared links");
            }
        }};
        start.arrive_and_wait();
        for (graph_t::key_t key = 800; key != 850; ++key) {
            borrowed_value_t value {replacement};
            expect(graph.replace(10, key, std::move(value), metric, context) == status_t::success_k,
                   "Writer could not replace a slot during a frozen read");
        }
        owner.reset();
    }
    expect(!graph_owner.bytes && !reader_scratch.bytes && !writer_scratch.bytes,
           "Parallel reader or writer leaked storage");
}

} // namespace unum::usearch::test::basic

int main() {
    using namespace unum::usearch::test::basic;
    check_snapshot_and_restore();
    check_savepoint_owner_lifetime();
    check_predicate_keeps_snapshot_immutable();
    check_heap_routing();
    check_payload_constructor_failure();
    check_failures();
    check_cancellation();
    check_parallel_reader();
    check_append_batch();
}
