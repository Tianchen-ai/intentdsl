// Backing memory for PyTorch CPU outputs. All tensor operations still
// run in the selected exit. Keep both allocation and growth in PyTorch.
#include <c10/core/CPUAllocator.h>
#include <torch/csrc/Storage.h>
#include <sched.h>
#include <unistd.h>
#include <array>
#include <memory>
#include <mutex>
#include <utility>

namespace {
constexpr size_t capacity = 256u << 20;

struct Block {
  size_t size = 0;
  cpu_set_t affinity{};
  c10::DataPtr data;
};

struct Pool {
  const pid_t pid = getpid();
  std::mutex lock;
  std::array<Block, 16> idle{};
  size_t bytes = 0;
  size_t next = 0;

  c10::DataPtr acquire(size_t n, const cpu_set_t &cpus) {
    std::lock_guard<std::mutex> guard(lock);
    for (auto &b : idle) {
      if (b.size == n && CPU_EQUAL(&b.affinity, &cpus)) {
        bytes -= n;
        // A moved-from DataPtr can retain its non-owning address.
        // Clear the slot explicitly and use size as the occupancy bit.
        b.size = 0;
        return std::exchange(b.data, c10::DataPtr{});
      }
    }
    return {};
  }

  void put(Block &b) {
    if (pid != getpid())
      return;
    // Release evicted buffers outside the pool lock.
    std::array<c10::DataPtr, 16> evicted{};
    std::lock_guard<std::mutex> guard(lock);
    // Drop old sizes, including blocks from an earlier affinity set.
    // If there is room, skip occupied slots during this rotation.
    for (size_t i = 0; i < idle.size(); ++i) {
      auto &slot = idle[next++ % idle.size()];
      if (slot.size && bytes + b.size <= capacity && i + 1 < idle.size())
        continue;
      bytes -= slot.size;
      slot.size = 0;
      evicted[i] = std::exchange(slot.data, c10::DataPtr{});
      if (bytes + b.size <= capacity) {
        bytes += b.size;
        slot = std::move(b);
        break;
      }
    }
  }
};

// Owned by the DataPtr, not by a Python Tensor wrapper. Views, DLPack
// exports and retained storage keep the block live. A growing resize
// replaces this DataPtr using the ordinary CPU allocator.
struct Lease {
  Block block;
  std::weak_ptr<Pool> owner;

  static void release(void *ptr) noexcept {
    std::unique_ptr<Lease> lease(static_cast<Lease *>(ptr));
    if (auto pool = lease->owner.lock())
      pool->put(lease->block);
  }
};

PyObject *reserve(PyObject *, PyObject *size) {
  const size_t n = PyLong_AsSize_t(size);
  if (PyErr_Occurred())
    return nullptr;
  try {
    auto *allocator = c10::GetCPUAllocator();
    if (!n || n > capacity / 2 || allocator != c10::GetDefaultCPUAllocator())
      Py_RETURN_NONE;
    static auto pool = std::make_shared<Pool>();
    cpu_set_t cpus{};
    // Never enter a mutex inherited from the parent after fork.
    if (getpid() != pool->pid || sched_getaffinity(0, sizeof(cpus), &cpus))
      Py_RETURN_NONE;
    auto data = pool->acquire(n, cpus);
    if (!data)
      data = allocator->allocate(n);
    auto *lease = new Lease{{n, cpus, std::move(data)}, pool};
    c10::DataPtr owned(lease->block.data.get(), lease, Lease::release, c10::kCPU);
    return THPStorage_Wrap(c10::Storage(c10::Storage::use_byte_size_t{}, n,
                                        std::move(owned), allocator, true));
  } catch (const std::exception &err) {
    PyErr_SetString(PyExc_RuntimeError, err.what());
    return nullptr;
  }
}

PyMethodDef methods[] = {{"reserve", reserve, METH_O, nullptr}, {nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_intent_cpu_storage", nullptr, -1, methods};
} // namespace

PyMODINIT_FUNC PyInit__intent_cpu_storage() { return PyModule_Create(&module); }
