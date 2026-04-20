/*
 * ============================================================
 * Traffic Flow Optimization System Using Graph Theory
 * ============================================================
 * Language  : C++17
 * Author    : CEP Project Solution
 * Description:
 *   Models an urban road network as a directed graph and
 *   simulates vehicle movement with:
 *     - Congestion-aware travel time (BPR function)
 *     - Queue-based intersection modeling
 *     - Adaptive traffic signal control
 *     - Dynamic shortest-path routing (Dijkstra)
 *     - Performance metric tracking
 * ============================================================
 */

#include <iostream>
#include <vector>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <limits>
#include <cmath>
#include <string>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cassert>
#include <stdexcept>

 // ============================================================
 // CONSTANTS
 // ============================================================
static const double INF = std::numeric_limits<double>::infinity();
static const double ALPHA = 0.15;   // BPR congestion sensitivity
static const double BETA = 4.0;    // BPR nonlinearity factor
static const int    GREEN_DURATION = 3;    // default green-phase length (steps)
static const int    QUEUE_THRESHOLD = 2;   // queue below which signal rotates

// ============================================================
// SECTION 1 – Road Network Model
// ============================================================

/*
 * Edge represents a directed road segment e_{ij}.
 * All per-edge state lives here.
 */
struct Edge {
    int    id;            // unique edge id
    int    from;          // source node  i
    int    to;            // dest   node  j
    double length;        // l_{ij}  physical length
    double maxSpeed;      // v^max_{ij}
    int    capacity;      // c_{ij}  max vehicles on road
    int    muDischarge;   // μ_{ij}  max discharge rate per step

    // --- dynamic state ---
    int    flow;          // f_{ij}(t)  vehicles on road
    int    queue;         // Q_{ij}(t)  vehicles waiting at node j
    double travelTime;    // w_{ij}(t)  current travel time (steps)
    int    signalState;   // g_{ij}(t)  1=green, 0=red
    int    greenTimer;    // remaining steps at green for this edge

    Edge(int id, int from, int to, double len, double spd, int cap, int mu)
        : id(id), from(from), to(to), length(len), maxSpeed(spd),
        capacity(cap), muDischarge(mu),
        flow(0), queue(0), travelTime(0.0),
        signalState(0), greenTimer(0)
    {
        travelTime = freeTravelTime();
    }

    // w^free_{ij} = l / v^max
    double freeTravelTime() const {
        if (maxSpeed <= 0.0) throw std::invalid_argument("maxSpeed must be > 0");
        return length / maxSpeed;
    }

    // BPR travel time: w_{ij}(t) = w^free * (1 + α*(f/c)^β)
    double computeTravelTime() const {
        if (capacity <= 0) throw std::invalid_argument("capacity must be > 0");
        double rho = static_cast<double>(flow) / capacity;
        return freeTravelTime() * (1.0 + ALPHA * std::pow(rho, BETA));
    }

    // ρ_{ij} = f / c
    double congestionLevel() const {
        return (capacity > 0) ? static_cast<double>(flow) / capacity : 0.0;
    }
};

// ============================================================
// SECTION 2 – Vehicle Model
// ============================================================

/*
 * Each vehicle is an independent entity with source, destination,
 * current edge, remaining travel time, and status.
 */
enum class VehicleStatus { MOVING, WAITING, ARRIVED };

struct Vehicle {
    int            id;
    int            source;
    int            destination;
    int            currentEdgeId;   // -1 if not on any edge
    int            remainingTime;   // r_v(t)
    VehicleStatus  status;
    double         totalTravelTime; // accumulated travel time
    std::vector<int> plannedPath;   // sequence of node ids
    int            pathIndex;       // next node index in path

    Vehicle(int id, int src, int dst)
        : id(id), source(src), destination(dst),
        currentEdgeId(-1), remainingTime(0),
        status(VehicleStatus::WAITING),
        totalTravelTime(0.0), pathIndex(0)
    {
    }
};

// ============================================================
// SECTION 3 – Graph / Road Network
// ============================================================

class RoadNetwork {
public:
    int numNodes;
    std::vector<Edge>                    edges;
    // adjacency: node -> list of edge ids leaving that node
    std::unordered_map<int, std::vector<int>> adj;
    // edge lookup by (from,to)
    std::map<std::pair<int, int>, int>    edgeIndex;

    explicit RoadNetwork(int n) : numNodes(n) {}

    /*
     * Add a directed road from `from` to `to`.
     * Returns the edge id.
     */
    int addEdge(int from, int to, double length, double maxSpeed,
        int capacity, int muDischarge)
    {
        if (from < 0 || from >= numNodes || to < 0 || to >= numNodes)
            throw std::out_of_range("Node index out of range");
        if (length <= 0 || maxSpeed <= 0 || capacity <= 0 || muDischarge <= 0)
            throw std::invalid_argument("Edge parameters must be positive");

        int eid = static_cast<int>(edges.size());
        edges.emplace_back(eid, from, to, length, maxSpeed, capacity, muDischarge);
        adj[from].push_back(eid);
        edgeIndex[{from, to}] = eid;
        return eid;
    }

    // Returns edge id or -1 if not found
    int getEdgeId(int from, int to) const {
        auto it = edgeIndex.find({ from, to });
        return (it != edgeIndex.end()) ? it->second : -1;
    }

    Edge& getEdge(int eid) { return edges.at(eid); }
    const Edge& getEdge(int eid) const { return edges.at(eid); }
};

// ============================================================
// SECTION 4 – Dijkstra's Shortest Path (current travel times)
// ============================================================

/*
 * Returns shortest path (list of node ids) from src to dst
 * using current edge travel times as costs.
 * Returns empty vector if no path exists.
 */
std::vector<int> dijkstra(const RoadNetwork& G, int src, int dst)
{
    if (src == dst) return { src };

    std::vector<double> dist(G.numNodes, INF);
    std::vector<int>    prev(G.numNodes, -1);
    dist[src] = 0.0;

    // min-heap: (distance, node)
    using pdi = std::pair<double, int>;
    std::priority_queue<pdi, std::vector<pdi>, std::greater<pdi>> pq;
    pq.push({ 0.0, src });

    while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        if (d > dist[u]) continue;   // stale entry
        if (u == dst) break;

        auto it = G.adj.find(u);
        if (it == G.adj.end()) continue;
        for (int eid : it->second) {
            const Edge& e = G.getEdge(eid);
            double nd = dist[u] + e.travelTime;
            if (nd < dist[e.to]) {
                dist[e.to] = nd;
                prev[e.to] = u;
                pq.push({ nd, e.to });
            }
        }
    }

    if (dist[dst] == INF) return {};   // unreachable

    // Reconstruct path
    std::vector<int> path;
    for (int cur = dst; cur != -1; cur = prev[cur])
        path.push_back(cur);
    std::reverse(path.begin(), path.end());
    return path;
}

// ============================================================
// SECTION 5 – Traffic Signal Controller
// ============================================================

/*
 * For each intersection j, exactly one incoming edge may be
 * green at a time.  The edge with the maximum queue length is
 * chosen (adaptive policy).  A green lasts GREEN_DURATION steps
 * or until queue < QUEUE_THRESHOLD.
 */
class SignalController {
public:
    // intersection id -> currently-green edge id (-1 = none)
    std::unordered_map<int, int> greenEdge;
    std::unordered_map<int, int> greenCountdown;

    /*
     * Update signals for all intersections.
     * Called once per simulation step BEFORE vehicle discharge.
     */
    void update(RoadNetwork& G)
    {
        // Build map: node -> list of incoming edge ids
        std::unordered_map<int, std::vector<int>> incoming;
        for (auto& e : G.edges)
            incoming[e.to].push_back(e.id);

        for (auto& [node, inEdges] : incoming) {
            if (inEdges.empty()) continue;

            int curGreen = greenEdge.count(node) ? greenEdge[node] : -1;
            int& countdown = greenCountdown[node];

            // First time or countdown expired or queue dropped below threshold
            bool rotate = false;
            if (curGreen == -1) {
                rotate = true;
            }
            else {
                --countdown;
                if (countdown <= 0) rotate = true;
                else if (G.getEdge(curGreen).queue < QUEUE_THRESHOLD) rotate = true;
            }

            if (rotate) {
                // Find incoming edge with maximum queue
                int bestEdge = -1;
                int maxQueue = -1;
                for (int eid : inEdges) {
                    if (G.getEdge(eid).queue > maxQueue) {
                        maxQueue = G.getEdge(eid).queue;
                        bestEdge = eid;
                    }
                }
                // If all queues are 0, keep or pick first
                if (maxQueue == 0 && curGreen != -1) {
                    bestEdge = curGreen; // no change needed
                }
                else if (bestEdge == -1) {
                    bestEdge = inEdges[0];
                }
                greenEdge[node] = bestEdge;
                greenCountdown[node] = GREEN_DURATION;
                curGreen = bestEdge;
            }

            // Set signal states: only curGreen gets 1
            for (int eid : inEdges)
                G.getEdge(eid).signalState = (eid == curGreen) ? 1 : 0;
        }
    }
};

// ============================================================
// SECTION 6 – Performance Metrics
// ============================================================

struct Metrics {
    double totalTravelTime = 0.0;
    double totalDelay = 0.0;
    int    vehiclesArrived = 0;
    int    totalVehicles = 0;
    int    simStep = 0;

    void record(const Vehicle& v, double freeTT) {
        ++vehiclesArrived;
        totalTravelTime += v.totalTravelTime;
        totalDelay += std::max(0.0, v.totalTravelTime - freeTT);
    }

    void print(const RoadNetwork& G, int step) const {
        double avgTT = vehiclesArrived > 0 ? totalTravelTime / vehiclesArrived : 0;
        double avgDelay = vehiclesArrived > 0 ? totalDelay / vehiclesArrived : 0;
        double throughput = (step > 0) ? static_cast<double>(vehiclesArrived) / step : 0;

        double sumCong = 0.0;
        for (auto& e : G.edges) sumCong += e.congestionLevel();
        double avgCong = G.edges.empty() ? 0.0 : sumCong / G.edges.size();

        std::cout << "\n========== Performance Metrics (Step " << step << ") ==========\n";
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "  Vehicles Arrived        : " << vehiclesArrived
            << " / " << totalVehicles << "\n";
        std::cout << "  Average Travel Time     : " << avgTT << " units\n";
        std::cout << "  Average Delay           : " << avgDelay << " units\n";
        std::cout << "  Throughput              : " << throughput << " veh/step\n";
        std::cout << "  Average Congestion (ρ)  : " << avgCong << "\n";
        std::cout << "=============================================================\n";
    }
};

// ============================================================
// SECTION 7 – Simulation Engine
// ============================================================

class Simulator {
public:
    RoadNetwork& G;
    SignalController      signals;
    std::vector<Vehicle>  vehicles;
    Metrics               metrics;
    int                   step;

    explicit Simulator(RoadNetwork& g) : G(g), step(0) {}

    /*
     * Add a vehicle that will be injected into the simulation.
     */
    int addVehicle(int src, int dst) {
        int vid = static_cast<int>(vehicles.size());
        vehicles.emplace_back(vid, src, dst);
        ++metrics.totalVehicles;
        return vid;
    }

    /*
     * Run the simulation for `maxSteps` time steps.
     */
    void run(int maxSteps)
    {
        // Initial route computation for all vehicles
        for (auto& v : vehicles)
            computeRoute(v);

        for (int t = 0; t < maxSteps; ++t) {
            ++step;
            std::cout << "\n--- Step " << step << " ---\n";

            // 1) Update signal states
            signals.update(G);

            // 2) Compute vehicle discharges d_{ij}(t) for each edge
            std::unordered_map<int, int> discharge; // edgeId -> d_{ij}
            for (auto& e : G.edges) {
                if (e.signalState == 1 && e.queue > 0) {
                    // Find available capacity on next edges leaving e.to
                    int availNext = INF_CAP(G, e.to);
                    int d = std::min({ e.queue, e.muDischarge, availNext });
                    discharge[e.id] = d;
                }
                else {
                    discharge[e.id] = 0;
                }
            }

            // 3) Update remaining travel times; collect vehicles reaching intersection
            std::unordered_map<int, std::vector<int>> arrivedAtNode; // node -> [veh ids]
            for (auto& v : vehicles) {
                if (v.status != VehicleStatus::MOVING) continue;
                v.remainingTime--;
                v.totalTravelTime++;
                if (v.remainingTime <= 0) {
                    // Vehicle completed current edge, add to queue at to-node
                    const Edge& ce = G.getEdge(v.currentEdgeId);
                    arrivedAtNode[ce.to].push_back(v.id);
                    v.status = VehicleStatus::WAITING;
                }
            }

            // 4) Update flow: x_{ij} = count of vehicles that left edge
            //    f_{ij}(t+1) = f_{ij}(t) + a_{ij} - x_{ij}
            //    Q_{ij}(t+1) = Q_{ij}(t) + x_{ij} - d_{ij}
            for (auto& e : G.edges) {
                int xij = static_cast<int>(arrivedAtNode[e.to].size()); // rough proxy; refined below
                (void)xij; // actual update done per-vehicle below
            }

            // 5) Handle vehicles that entered the queue at intersection
            for (auto& [node, vids] : arrivedAtNode) {
                for (int vid : vids) {
                    auto& v = vehicles[vid];
                    G.getEdge(v.currentEdgeId).flow =
                        std::max(0, G.getEdge(v.currentEdgeId).flow - 1);
                    G.getEdge(v.currentEdgeId).queue++;
                    // Check if destination reached
                    if (node == v.destination) {
                        v.status = VehicleStatus::ARRIVED;
                        G.getEdge(v.currentEdgeId).queue =
                            std::max(0, G.getEdge(v.currentEdgeId).queue - 1);
                        // compute free travel time along taken path for delay metric
                        double freeTT = estimateFreeTT(v);
                        metrics.record(v, freeTT);
                        std::cout << "  [ARRIVED] Vehicle " << v.id
                            << " reached node " << node
                            << " (travel=" << v.totalTravelTime << ")\n";
                    }
                }
            }

            // 6) Discharge vehicles from queues (green signal)
            for (auto& e : G.edges) {
                int d = discharge[e.id];
                if (d <= 0) continue;

                // Gather WAITING vehicles whose current edge is e and are at e.to
                std::vector<int> waiters;
                for (auto& v : vehicles) {
                    if (v.status == VehicleStatus::WAITING &&
                        v.currentEdgeId == e.id) {
                        waiters.push_back(v.id);
                        if ((int)waiters.size() >= d) break;
                    }
                }

                for (int vid : waiters) {
                    auto& v = vehicles[vid];
                    // Re-route from current node
                    int curNode = e.to;
                    v.plannedPath = dijkstra(G, curNode, v.destination);
                    v.pathIndex = 0;

                    if (v.plannedPath.size() < 2) {
                        // Already at destination or unreachable; mark arrived
                        v.status = VehicleStatus::ARRIVED;
                        e.queue = std::max(0, e.queue - 1);
                        double freeTT = estimateFreeTT(v);
                        metrics.record(v, freeTT);
                        continue;
                    }

                    int nextNode = v.plannedPath[1];
                    int nextEid = G.getEdgeId(curNode, nextNode);
                    if (nextEid == -1) continue; // no road

                    Edge& ne = G.getEdge(nextEid);
                    if (ne.flow >= ne.capacity) continue; // next edge full

                    // Move vehicle to next edge
                    e.queue = std::max(0, e.queue - 1);
                    ne.flow++;
                    v.currentEdgeId = nextEid;
                    v.remainingTime = std::max(1, (int)std::ceil(ne.travelTime));
                    v.status = VehicleStatus::MOVING;
                    v.pathIndex = 1;
                }
            }

            // 7) Inject vehicles still waiting at source (not yet on any edge)
            for (auto& v : vehicles) {
                if (v.status == VehicleStatus::WAITING && v.currentEdgeId == -1) {
                    // Try to place on first edge of route
                    if (v.plannedPath.size() < 2) {
                        computeRoute(v);
                        if (v.plannedPath.size() < 2) continue;
                    }
                    int nextNode = v.plannedPath[1];
                    int eid = G.getEdgeId(v.source, nextNode);
                    if (eid == -1) continue;
                    Edge& ne = G.getEdge(eid);
                    if (ne.flow >= ne.capacity) continue; // wait
                    ne.flow++;
                    v.currentEdgeId = eid;
                    v.remainingTime = std::max(1, (int)std::ceil(ne.travelTime));
                    v.status = VehicleStatus::MOVING;
                }
            }

            // 8) Recalculate travel times on all edges
            for (auto& e : G.edges)
                e.travelTime = e.computeTravelTime();

            // 9) Print step summary
            printStepSummary();

            // Early exit if all vehicles arrived
            if (allArrived()) {
                std::cout << "\nAll vehicles have arrived. Simulation complete.\n";
                break;
            }
        }
    }

private:
    void computeRoute(Vehicle& v) {
        v.plannedPath = dijkstra(G, v.source, v.destination);
        v.pathIndex = 0;
    }

    // Estimate free-flow travel time along planned path
    double estimateFreeTT(const Vehicle& v) const {
        double tt = 0.0;
        for (size_t i = 0; i + 1 < v.plannedPath.size(); ++i) {
            int eid = G.getEdgeId(v.plannedPath[i], v.plannedPath[i + 1]);
            if (eid != -1) tt += G.getEdge(eid).freeTravelTime();
        }
        return std::max(1.0, tt);
    }

    // Available capacity in best outgoing edge from node
    int INF_CAP(const RoadNetwork& g, int node) const {
        auto it = g.adj.find(node);
        if (it == g.adj.end()) return 0;
        int best = 0;
        for (int eid : it->second) {
            const Edge& e = g.getEdge(eid);
            best = std::max(best, e.capacity - e.flow);
        }
        return best;
    }

    bool allArrived() const {
        for (auto& v : vehicles)
            if (v.status != VehicleStatus::ARRIVED) return false;
        return true;
    }

    void printStepSummary() const {
        std::cout << "  Edge States:\n";
        std::cout << "  " << std::left
            << std::setw(6) << "EID"
            << std::setw(8) << "From"
            << std::setw(8) << "To"
            << std::setw(8) << "Flow"
            << std::setw(8) << "Cap"
            << std::setw(8) << "Queue"
            << std::setw(8) << "Signal"
            << std::setw(10) << "TrvTime"
            << std::setw(8) << "Congst"
            << "\n";
        for (auto& e : G.edges) {
            std::cout << "  "
                << std::setw(6) << e.id
                << std::setw(8) << e.from
                << std::setw(8) << e.to
                << std::setw(8) << e.flow
                << std::setw(8) << e.capacity
                << std::setw(8) << e.queue
                << std::setw(8) << (e.signalState ? "GREEN" : "RED")
                << std::setw(10) << std::fixed << std::setprecision(2) << e.travelTime
                << std::setw(8) << std::fixed << std::setprecision(2) << e.congestionLevel()
                << "\n";
        }
        int moving = 0, waiting = 0, arrived = 0;
        for (auto& v : vehicles) {
            if (v.status == VehicleStatus::MOVING)  ++moving;
            else if (v.status == VehicleStatus::WAITING) ++waiting;
            else                                          ++arrived;
        }
        std::cout << "  Vehicles — Moving: " << moving
            << "  Waiting: " << waiting
            << "  Arrived: " << arrived << "\n";
    }
};

// ============================================================
// SECTION 8 – Input Validation Helpers
// ============================================================

bool getValidatedInt(const std::string& prompt, int minVal, int maxVal, int& out) {
    while (true) {
        std::cout << prompt;
        std::string line;
        if (!std::getline(std::cin, line)) return false;
        std::istringstream ss(line);
        int val;
        if (ss >> val && !(ss >> line)) {   // ensure no trailing garbage
            if (val >= minVal && val <= maxVal) {
                out = val;
                return true;
            }
        }
        std::cout << "  [ERROR] Please enter an integer in ["
            << minVal << ", " << maxVal << "].\n";
    }
}

bool getValidatedDouble(const std::string& prompt, double minVal, double& out) {
    while (true) {
        std::cout << prompt;
        std::string line;
        if (!std::getline(std::cin, line)) return false;
        std::istringstream ss(line);
        double val;
        if (ss >> val && !(ss >> line)) {
            if (val >= minVal) {
                out = val;
                return true;
            }
        }
        std::cout << "  [ERROR] Please enter a number >= " << minVal << ".\n";
    }
}

// ============================================================
// SECTION 9 – Main Menu / Interactive Interface
// ============================================================

void printBanner() {
    std::cout << R"(
╔══════════════════════════════════════════════════════════════╗
║     TRAFFIC FLOW OPTIMIZATION SYSTEM  —  Graph Theory        ║
╚══════════════════════════════════════════════════════════════╝
)";
}

void printMenu() {
    std::cout << "\n  MAIN MENU\n"
        << "  1. Add Road (Edge)\n"
        << "  2. Add Vehicle\n"
        << "  3. Run Simulation\n"
        << "  4. Show Network Info\n"
        << "  5. Load Demo Network\n"
        << "  6. Exit\n"
        << "  Choice: ";
}

/*
 * Demo network: 5-node city grid
 *
 *   0 ──► 1 ──► 2
 *   │     │     │
 *   ▼     ▼     ▼
 *   3 ──► 4 ──► 2
 *
 * (node 2 is the common sink for demonstration)
 */
void loadDemo(RoadNetwork& G, Simulator& sim) {
    //                from  to  len  speed  cap  mu
    G.addEdge(0, 1, 1.0, 1.0, 5, 2);
    G.addEdge(1, 2, 1.0, 1.0, 5, 2);
    G.addEdge(0, 3, 1.0, 0.8, 4, 2);
    G.addEdge(3, 4, 1.0, 0.8, 4, 2);
    G.addEdge(4, 2, 1.0, 0.8, 4, 2);
    G.addEdge(1, 4, 1.0, 0.9, 3, 1);

    // Add vehicles: some go 0→2, some go 0→2 via different paths
    sim.addVehicle(0, 2);
    sim.addVehicle(0, 2);
    sim.addVehicle(0, 2);
    sim.addVehicle(3, 2);
    sim.addVehicle(1, 2);

    std::cout << "  Demo network loaded: 5 nodes, 6 edges, 5 vehicles.\n";
}

void showNetworkInfo(const RoadNetwork& G, const Simulator& sim) {
    std::cout << "\n  Nodes: " << G.numNodes << "\n";
    std::cout << "  Edges: " << G.edges.size() << "\n";
    for (auto& e : G.edges) {
        std::cout << "    Edge " << e.id << ": " << e.from << " → " << e.to
            << "  len=" << e.length << "  speed=" << e.maxSpeed
            << "  cap=" << e.capacity << "  mu=" << e.muDischarge << "\n";
    }
    std::cout << "  Vehicles: " << sim.vehicles.size() << "\n";
    for (auto& v : sim.vehicles) {
        std::string st = (v.status == VehicleStatus::MOVING) ? "MOVING" :
            (v.status == VehicleStatus::WAITING) ? "WAITING" : "ARRIVED";
        std::cout << "    V" << v.id << ": " << v.source << " → " << v.destination
            << "  [" << st << "]\n";
    }
}

int main() {
    printBanner();

    int N = 0;
    getValidatedInt("  Enter number of intersections (nodes): ", 2, 1000, N);

    RoadNetwork G(N);
    Simulator   sim(G);

    bool running = true;
    while (running) {
        printMenu();
        std::string line;
        std::getline(std::cin, line);
        std::istringstream ss(line);
        int choice = 0;
        ss >> choice;

        switch (choice) {
        case 1: {   // Add Edge
            int from, to, cap, mu;
            double len, spd;
            std::cout << "  From node: "; getValidatedInt("", 0, N - 1, from);
            std::cout << "  To   node: "; getValidatedInt("", 0, N - 1, to);
            getValidatedDouble("  Length (>0): ", 0.001, len);
            getValidatedDouble("  Max speed (>0): ", 0.001, spd);
            getValidatedInt("  Capacity (>0): ", 1, 100000, cap);
            getValidatedInt("  Discharge rate (>0): ", 1, cap, mu);
            try {
                int eid = G.addEdge(from, to, len, spd, cap, mu);
                std::cout << "  Edge " << eid << " added.\n";
            }
            catch (std::exception& e) {
                std::cout << "  [ERROR] " << e.what() << "\n";
            }
            break;
        }
        case 2: {   // Add Vehicle
            int src, dst;
            std::cout << "  Source node: ";      getValidatedInt("", 0, N - 1, src);
            std::cout << "  Destination node: "; getValidatedInt("", 0, N - 1, dst);
            if (src == dst) {
                std::cout << "  [ERROR] Source and destination must differ.\n";
            }
            else {
                int vid = sim.addVehicle(src, dst);
                std::cout << "  Vehicle " << vid << " added (" << src << " → " << dst << ").\n";
            }
            break;
        }
        case 3: {   // Run Simulation
            if (G.edges.empty()) {
                std::cout << "  [ERROR] No edges in network. Add roads first.\n";
                break;
            }
            if (sim.vehicles.empty()) {
                std::cout << "  [ERROR] No vehicles added.\n";
                break;
            }
            int steps;
            getValidatedInt("  Max simulation steps: ", 1, 10000, steps);
            sim.run(steps);
            sim.metrics.print(G, sim.step);
            break;
        }
        case 4:
            showNetworkInfo(G, sim);
            break;
        case 5:
            loadDemo(G, sim);
            break;
        case 6:
            running = false;
            std::cout << "  Goodbye.\n";
            break;
        default:
            std::cout << "  [ERROR] Invalid choice. Please enter 1-6.\n";
        }
    }
    return 0;
}