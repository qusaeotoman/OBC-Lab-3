#include <systemc.h>
#include <vector>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <sstream>

using namespace sc_core;
using namespace sc_dt;
using namespace std;

// Configuration
const sc_time T_COMM_PER_TRANSACTION = sc_time(1, SC_NS);
const unsigned WORDS_PER_TRANSACTION = 4;
typedef float word_t;
static const bool DEBUG = false;
static unsigned global_done_count = 0;
// Helper
inline unsigned ceil_div(unsigned a, unsigned b) {
    return (a + b - 1) / b;
}

// SharedMemory
struct SharedMemory : sc_module {
    vector<word_t> mem;
    unsigned total_transactions;
    unsigned total_words_transferred;
    unsigned total_bytes;
    vector<unsigned> per_pe_transactions;

    SC_HAS_PROCESS(SharedMemory);
    
    SharedMemory(sc_module_name name, unsigned size_words = 131072, unsigned num_pes = 4)
    : sc_module(name), mem(size_words, 0.0f), total_transactions(0), 
      total_words_transferred(0), total_bytes(0), per_pe_transactions(num_pes, 0) {}
    
    void set_num_pes(unsigned n) {
        per_pe_transactions.assign(n, 0);
    }

    void write_block(unsigned pe_id, unsigned addr, const vector<word_t>& data, unsigned words) {
        if (addr + words > mem.size()) {
            SC_REPORT_ERROR("SharedMemory", "write_block out of bounds");
            return;
        }
        for (unsigned i = 0; i < words; ++i) {
            mem[addr + i] = data[i];
        }
        unsigned transactions = ceil_div(words, WORDS_PER_TRANSACTION);
        total_transactions += transactions;
        total_words_transferred += words;
        total_bytes += words * sizeof(word_t);

        if (pe_id < per_pe_transactions.size()) {
            per_pe_transactions[pe_id] += transactions;
        }

        wait(T_COMM_PER_TRANSACTION * transactions);
    }

    void read_block(unsigned pe_id, unsigned addr, vector<word_t>& out, unsigned words) {
        if (addr + words > mem.size()) {
            SC_REPORT_ERROR("SharedMemory", "read_block out of bounds");
            return;
        }
        out.resize(words);
        for (unsigned i = 0; i < words; ++i) {
            out[i] = mem[addr + i];
        }
        unsigned transactions = ceil_div(words, WORDS_PER_TRANSACTION);
        total_transactions += transactions;
        total_words_transferred += words;
        total_bytes += words * sizeof(word_t);

        if (pe_id < per_pe_transactions.size()) {
            per_pe_transactions[pe_id] += transactions;
        }

        wait(T_COMM_PER_TRANSACTION * transactions);
    }

    void reset_profile() {
        total_transactions = 0;
        total_words_transferred = 0;
        total_bytes = 0;
        fill(per_pe_transactions.begin(), per_pe_transactions.end(), 0);
    }
};

// PE
struct PE : sc_module {
    unsigned pe_id;
    SharedMemory* shm;
    sc_event start_evt;
    sc_event done_evt;

    vector<word_t> local_weights;
    vector<word_t> local_inputs;
    vector<word_t> local_outputs;

    struct MapEntry {
        unsigned layer_idx;
        unsigned neuron_start;
        unsigned neuron_end;
        unsigned weight_offset;
        unsigned bias_offset;
        unsigned output_offset;
        unsigned input_offset;  // ← عنوان الإدخال للطبقة الحالية
        unsigned in_size;
        
        MapEntry() : layer_idx(0), neuron_start(0), neuron_end(0), 
                    weight_offset(0), bias_offset(0), output_offset(0), 
                    input_offset(0), in_size(0) {}
    };

    vector<MapEntry> assignments;

    SC_HAS_PROCESS(PE);
    
    PE(sc_module_name name, unsigned id, SharedMemory* mem) 
    : sc_module(name), pe_id(id), shm(mem) {
        SC_THREAD(run);
        sensitive << start_evt;
        //dont_initialize();
        cout << "DEBUG: PE" << pe_id << " constructed and registered." << endl;
    }

    void add_assignment(const MapEntry& m) {
        assignments.push_back(m);
    }

    void clear_assignments() {
        assignments.clear();
    }

    void run() {
        while (true) {
            wait(start_evt);
            cout << "DEBUG: PE" << pe_id << " started running." << endl;
            if (DEBUG) cout << sc_time_stamp() << " PE" << pe_id << " started" << endl;
            if (assignments.empty()) {
            cout << "PE" << pe_id << " has no assignments, skipping." << endl;
            done_evt.notify();
            continue;
        }
            for (const auto& me : assignments) {
                unsigned neurons = me.neuron_end - me.neuron_start;
                unsigned in_size = me.in_size;

                // Read weights
                if (neurons * in_size > 0) {
                    vector<word_t> tmp;
                    shm->read_block(pe_id, me.weight_offset + me.neuron_start * in_size, tmp, neurons * in_size);
                    local_weights = tmp;
                }

                // Read biases
                vector<word_t> biases;
                if (neurons > 0) {
                    shm->read_block(pe_id, me.bias_offset + me.neuron_start, biases, neurons);
                }

                // Read inputs from correct address (input_offset)
                vector<word_t> inputs;
                shm->read_block(pe_id, me.input_offset, inputs, in_size);

                // Compute (sig)
                local_outputs.assign(neurons, 0.0f);
                for (unsigned n = 0; n < neurons; ++n) {
                    float acc = (n < biases.size()) ? biases[n] : 0.0f;
                    for (unsigned k = 0; k < in_size; ++k) {
                        unsigned w_idx = n * in_size + k;
                        float w = (w_idx < local_weights.size()) ? local_weights[w_idx] : 0.0f;
                        float x = (k < inputs.size()) ? inputs[k] : 0.0f;
                        acc += w * x;
                    }
                    //local_outputs[n] = max(acc, 0.0f);  // ReLU
                    local_outputs[n] = 1.0f / (1.0f + expf(-acc));  // Sigmoid
                }

                // Write outputs
                shm->write_block(pe_id, me.output_offset, local_outputs, neurons);
            }
            cout << "DEBUG: PE" << pe_id << " sending done_evt." << endl;
            done_evt.notify();  //// 📢 إشعار الانتهاء
            global_done_count++;
            if (DEBUG) cout << sc_time_stamp() << " PE" << pe_id << " done" << endl;
        }
    }
};

// IOController
struct IOController : sc_module {
    SharedMemory* shm;
    vector<PE*> pes;
    unsigned num_pes;

    SC_HAS_PROCESS(IOController);
    
    IOController(sc_module_name name, SharedMemory* mem, const vector<PE*>& pe_list)
    : sc_module(name), shm(mem), pes(pe_list), num_pes(pe_list.size()) {
        SC_THREAD(controller_thread);
    }

    void write_to_shm_block(unsigned addr, const vector<word_t>& v) {
    shm->write_block(0, addr, v, v.size());  // أو لا تمرر PE_ID على الإطلاق
    }

    void distribute_mapping(unsigned layer_idx, unsigned in_size, unsigned out_size, 
                           unsigned weight_base, unsigned bias_base, unsigned output_base,
                           unsigned input_base) {
        for (unsigned pid = 0; pid < num_pes; ++pid) {
                    // توزيع تام بالتناوب (أقصى عدالة)
unsigned start = 0;
unsigned end   = 0;

for (unsigned n = 0; n < out_size; n++) {
    if (n % num_pes == pid) {  // كل نيوترون يُعطى لـ PE بالتناوب
        if (start == 0 && n != 0) start = n;  // أول نيوترون لهذا PE
        end = n + 1;  // آخر نيوترون + 1
    }
}

// إذا لم يُعطَ هذا PE أي نيوترون
if (start == 0 && end == 0) {
    start = 0;
    end   = 0;
}

            if (start >= end) continue;
            
            PE::MapEntry me;
            me.layer_idx = layer_idx;
            me.neuron_start = start;
            me.neuron_end = end;
            me.weight_offset = weight_base;
            me.bias_offset = bias_base;
            me.output_offset = output_base + start;
            me.input_offset = input_base;   // ← عنوان الإدخال الصحيح
            me.in_size = in_size;
            pes[pid]->add_assignment(me);
        }
    }

    void controller_thread() {
        std::vector<std::vector<std::pair<unsigned,unsigned>>> experiments = {
            { {49, 10}, {10, 3} },          // شبكة 1
            { {49, 20}, {20, 3} },          // شبكة 2
            { {49, 20}, {20, 10}, {10, 3} } // شبكة 3
        };

        unsigned experiment_id = 0;
        for (const auto& net_def : experiments) {
            shm->reset_profile();
            for (auto& p : pes) p->clear_assignments();
            global_done_count = 0;
            std::cout << "=============================================\n";
            std::cout << "Starting experiment " << (experiment_id + 1) << " (";
            cout << "DEBUG: Starting experiment " << experiment_id+1 << " with num_pes=" << num_pes << endl;
            for (const auto& l : net_def) std::cout << l.first << "->" << l.second << " ";
            std::cout << ")\n";

            unsigned shm_cursor = 1024;
            unsigned layer_idx = 0;
            unsigned current_input_addr = 0;  // الطبقة الأولى تقرأ من 0

            // Input vector at address 0
            std::vector<word_t> input0(net_def.front().first, 1.0f);
            write_to_shm_block(0, input0);

            for (const auto& layer : net_def) {
                unsigned in_size = layer.first;
                unsigned out_size = layer.second;

                // Weights
                unsigned weight_base = shm_cursor;
                std::vector<word_t> weights(out_size * in_size);
                for (unsigned i = 0; i < weights.size(); ++i)
                    weights[i] = 0.1f * ((i % 7) + 1);
                write_to_shm_block(weight_base, weights);
                shm_cursor += out_size * in_size;

                // Biases
                unsigned bias_base = shm_cursor;
                std::vector<word_t> biases(out_size, 0.5f);
                write_to_shm_block(bias_base, biases);
                shm_cursor += out_size;

                // Output area
                unsigned output_base = shm_cursor;
                shm_cursor += out_size;

                // توزيع المهام مع عنوان الإدخال الصحيح
                distribute_mapping(layer_idx, in_size, out_size, weight_base, bias_base, output_base, current_input_addr);
                
                // الطبقة التالية تقرأ من مخرجات هذه الطبقة
                current_input_addr = output_base;
                layer_idx++;
            }

            sc_time t_before = sc_time_stamp();

            // بدء جميع الـ PE
            cout << "DEBUG: Notifying all PEs to start..." << endl;
            wait(SC_ZERO_TIME);
            for (auto& p : pes) {
                p->start_evt.notify(SC_ZERO_TIME);
            }
            cout << "DEBUG: Waiting for PEs to finish..." << endl;
            // انتظار انتهاء الكل
            while (global_done_count < num_pes) {
                wait(sc_time(1, SC_NS));
            }

            sc_time t_after = sc_time_stamp();
            sc_time model_time = t_after - t_before;

            cout << fixed << setprecision(3);
            cout << ">>> Profiling Experiment " << (experiment_id + 1) << ":\n";
            cout << "Model-time: " << model_time << "\n";
            cout << "Total transactions: " << shm->total_transactions << "\n";
            cout << "Total words: " << shm->total_words_transferred << "\n";
            cout << "Total bytes: " << shm->total_bytes << "\n";
            cout << "Per-PE transactions:\n";
            for (unsigned pid = 0; pid < num_pes; ++pid) {
                unsigned t = shm->per_pe_transactions[pid];
                double util = (shm->total_transactions > 0) ? 100.0 * t / shm->total_transactions : 0.0;
                cout << "  PE" << pid << ": trans=" << t << " util~" << util << "%\n";
            }
            cout << "---------------------------------------------\n";

            experiment_id++;
        }

        cout << "All experiments completed.\n";
        sc_stop();
    }
};

// sc_main
int sc_main(int argc, char* argv[]) {
    unsigned num_pes = 2;
    if (argc > 1) {
        num_pes = atoi(argv[1]);
        if (num_pes < 1) num_pes = 1;
        if (num_pes > 8) num_pes = 8;
    }
    
    cout << "NeuroCore Simulation - num_pes=" << num_pes << endl;

    SharedMemory shm("shared_mem", 131072, num_pes);
    shm.set_num_pes(num_pes);

    vector<PE*> pes;
    for (unsigned i = 0; i < num_pes; i++) {
        ostringstream name;
        name << "PE_" << i;
        PE* p = new PE(name.str().c_str(), i, &shm);
        pes.push_back(p);
    }

    IOController io("io_ctrl", &shm, pes);
    sc_start();

    for (auto p : pes) delete p;

    return 0;
}