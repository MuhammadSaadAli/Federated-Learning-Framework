#pragma once
// Tiny test helper (no external test library needed).
// Macros are called FL_CHECK* because libtorch defines its own CHECK macro.

#include <cmath>
#include <exception>
#include <iostream>
#include <string>

namespace testing_lite {

inline int& failures() { static int n = 0; return n; }
inline int& checks() { static int n = 0; return n; }

inline void run(const std::string& name, void (*fn)()) {
  const int before = failures();
  std::cout << "[ RUN  ] " << name << std::endl;
  try {
    fn();
  } catch (const std::exception& e) {
    ++failures();
    std::cerr << "  EXCEPTION: " << e.what() << "\n";
  }
  std::cout << (failures() == before ? "[  OK  ] " : "[ FAIL ] ") << name << std::endl;
}

inline int finish() {
  std::cout << "\n" << checks() << " checks, " << failures() << " failed\n";
  return failures() == 0 ? 0 : 1;
}

}  // namespace testing_lite

#define FL_CHECK(cond)                                                                   \
  do {                                                                                \
    ++testing_lite::checks();                                                         \
    if (!(cond)) {                                                                    \
      ++testing_lite::failures();                                                     \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << "  " #cond << "\n";    \
    }                                                                                 \
  } while (0)

#define FL_CHECK_NEAR(a, b, tol)                                                         \
  do {                                                                                \
    ++testing_lite::checks();                                                         \
    const double va_ = (a), vb_ = (b);                                                \
    if (!(std::fabs(va_ - vb_) <= (tol))) {                                           \
      ++testing_lite::failures();                                                     \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << "  " #a " ~ " #b       \
                << "  (got " << va_ << " vs " << vb_ << ")\n";                        \
    }                                                                                 \
  } while (0)

#define FL_CHECK_THROWS(expr)                                                            \
  do {                                                                                \
    ++testing_lite::checks();                                                         \
    bool threw_ = false;                                                              \
    try { (void)(expr); } catch (...) { threw_ = true; }                              \
    if (!threw_) {                                                                    \
      ++testing_lite::failures();                                                     \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << "  expected throw: " #expr "\n"; \
    }                                                                                 \
  } while (0)
