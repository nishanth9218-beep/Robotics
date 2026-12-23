#pragma once

#include <cstdlib>
#include <iostream>

#define VIO_CHECK(cond)                                                     \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__                 \
                << " condition failed: " << #cond << "\n";                  \
      std::abort();                                                         \
    }                                                                       \
  } while (false)
