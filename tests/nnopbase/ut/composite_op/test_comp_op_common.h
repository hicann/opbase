/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TESTS_COMPOSITE_OP_TEST_COMP_OP_COMMON_H
#define TESTS_COMPOSITE_OP_TEST_COMP_OP_COMMON_H

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>

#include "gtest/gtest.h"

namespace op::internal::test {
// ExpandableRtsArgBuffer 测试用初始容量（远小于生产值，用于加速测试）
constexpr size_t TEST_LAUNCH_ARG_INIT_CAP = 1000;
constexpr size_t TEST_TILING_HOST_DATA_INIT_CAP = 2000;

// ExpandableRtsArgBuffer 扩容测试用极小容量（用于验证扩容触发逻辑）
constexpr size_t TEST_LAUNCH_ARG_EXPAND_CAP = 4;
constexpr size_t TEST_TILING_HOST_DATA_EXPAND_CAP = 4;

class ScopedEnvironmentVariable {
public:
    explicit ScopedEnvironmentVariable(const char* name) : name_(name)
    {
        const char* value = std::getenv(name_.c_str());
        if (value != nullptr) {
            existed_ = true;
            value_ = value;
        }
    }

    ~ScopedEnvironmentVariable()
    {
        if (existed_) {
            setenv(name_.c_str(), value_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    std::string name_;
    std::string value_;
    bool existed_{false};
};

// 压测用例在作用域内把标准输出丢弃。单测中日志直接写标准输出，压测循环的日志量很大。
// 用 dup/dup2 切换文件描述符 1，与 gtest 的 CaptureStdout 同机制；文件描述符是进程私有的，
// 作用域结束即恢复，用例崩溃时随进程销毁，不影响其他进程。析构后 gtest 的结果行正常输出。
// 需要看压测期间的日志时，把构造这一行注释掉即可。
class ScopedStressLogDiscard {
public:
    ScopedStressLogDiscard()
    {
        // 打印要在丢弃生效之前：之后标准输出不再可见
        const auto* info = testing::UnitTest::GetInstance()->current_test_info();
        fprintf(stdout, "[STRESS] %s.%s: stdout is discarded during the stress loop.\n",
                info == nullptr ? "unknown" : info->test_case_name(), info == nullptr ? "" : info->name());
        fflush(stdout);
        savedFd_ = dup(STDOUT_FILENO);
        devnullFd_ = open("/dev/null", O_WRONLY);
        if (devnullFd_ >= 0) {
            dup2(devnullFd_, STDOUT_FILENO);
        }
    }

    ~ScopedStressLogDiscard()
    {
        fflush(stdout);
        if (devnullFd_ >= 0) {
            dup2(savedFd_, STDOUT_FILENO);
            close(devnullFd_);
        }
        if (savedFd_ >= 0) {
            close(savedFd_);
        }
    }

    ScopedStressLogDiscard(const ScopedStressLogDiscard&) = delete;
    ScopedStressLogDiscard& operator=(const ScopedStressLogDiscard&) = delete;

private:
    int savedFd_{-1};
    int devnullFd_{-1};
};
} // namespace op::internal::test

#endif
