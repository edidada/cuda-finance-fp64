#include "finance/config.hpp"

#include "finance/error.hpp"
#include "finance_test.hpp"

int main() {
  {
    finance::EngineConfig config;
    config.validate();
    FT_CHECK(config.threads_per_block == 256);
    FT_CHECK(config.stream_count == 4);
    FT_CHECK(config.enable_cuda);
    FT_CHECK(!config.describe().empty());
  }

  {
    finance::EngineConfig config;
    config.threads_per_block = 100;
    FT_CHECK_THROWS(config.validate());
  }

  {
    finance::EngineConfig config;
    config.stream_count = 0;
    FT_CHECK_THROWS(config.validate());
  }

  {
    finance::EngineConfig config;
    config.memory_pool_bytes = 1024;
    FT_CHECK_THROWS(config.validate());
  }

  {
    finance::EngineConfig config;
    config.device_id = -1;
    FT_CHECK_THROWS(config.validate());
  }

  return finance_test::summary("test_config");
}
