/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <iostream>
#include <memory>
#include <stdlib.h>
#include <nlohmann/json.hpp>
#include <fstream>
#include <random>
#include <thread>
#include <pthread.h>
#include <fcntl.h>
#include <unistd.h>

#include "acl/acl.h"
#include "acl/acl_base.h"
#include "acl/acl_rt.h"

#include "aclnn/acl_meta.h"
#include "aclnn/aclnn_base.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "kernel_mgr.h"
#include "memset_ctx_holder.h"
#include "kernel_context_holder.h"
#include "op_kernel.h"
#include "op_ctx_def.h"
#include "op_run_context.h"
#include "rts_arg.h"
#include "opdev/op_def.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_cache.h"
#include "opdev/op_errno.h"
#include "individual_op_internal.h"
#include "thread_local_context.h"
#include "op_cache_internal.h"
#include "kernel_launcher.h"
#include "kernel_workspace.h"
#include "op_kernel_lib.h"
#include "depends/dump/dump_stub.h"
#include "depends/acl/aclrt_stub.h"
#include "test_comp_op_common.h"

using namespace op::internal;
using namespace op::internal::test;
using char_t = char;

typedef std::function<void(void)> Functional;

extern "C" void InitPTACacheThreadLocal();
extern "C" aclOpExecutor* PTAGetExecCache(uint64_t hash, uint64_t* workspaceSize);
extern "C" aclOpExecutor* PTAFindExecCache(uint8_t* buf, size_t len, uint64_t* workspaceSize);

class OpKernelMultiThreadUT : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        // aclInit(nullptr)
        setenv("ASCEND_OPP_PATH", OP_API_COMMON_UT_SRC_DIR, 1); // does overwrite
        GetThreadLocalContext().cacheHasFull_ = true;
        op::GenOpTypeId("QuantBatchMatmulV3");
    }

    static void TearDownTestCase() {}
};

static std::unique_ptr<OpKernelBin> CreateFakeOpKernelBin(bool genPlaceholder, bool hasDevPtrArg)
{
    uint32_t opType = op::OpTypeDict::ToOpType("QuantBatchMatmulV3");
    const char* p = std::getenv("ASCEND_OPP_PATH");
    EXPECT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(jsonPath, sizeof(jsonPath), sizeof(jsonPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/quant_batch_matmul_v3/"
               "QuantBatchMatmulV3_ND_ND_int8_int8_bf16_high_performance.json",
               p);
    snprintf_s(
        binPath, sizeof(binPath), sizeof(binPath),
        "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/add/Add_41dadce325b0f810d03359af2a38990b_high_performance.o",
        p);

    std::unique_ptr<OpKernelBin> kernelBin = std::make_unique<OpKernelBin>(
        opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, genPlaceholder, hasDevPtrArg);
    return std::move(kernelBin);
}

static bool CheckRtKernelLaunchCfgSchemMode(aclrtLaunchKernelCfg* cfg, uint8_t schemMode)
{
    for (size_t idx = 0U; idx < cfg->numAttrs; idx++) {
        if (cfg->attrs[idx].id == ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE) {
            EXPECT_EQ(cfg->attrs[idx].value.schemMode, schemMode);
            return true;
        }
    }
    return false;
}

static bool CheckRtKernelLaunchCfgLocalMemSize(aclrtLaunchKernelCfg* cfg, uint32_t dynUBufSize)
{
    for (size_t idx = 0U; idx < cfg->numAttrs; idx++) {
        if (cfg->attrs[idx].id == LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE) {
            EXPECT_EQ(cfg->attrs[idx].value.localMemorySize, dynUBufSize);
            return true;
        }
    }
    return false;
}

class MultiDoLaunchNormalTest2DumpStub : public Adx::DumpStub {
public:
    void* AdumpGetDFXInfoAddrForDynamic(uint32_t space, uint64_t& atomicIndex)
    {
        dfxInfoSpace_ = space;
        atomicIndex = 666;
        return (void*)dfxInfoMem_;
    }

    void CheckDFXInfoDump(const std::vector<uint64_t>& tensorSizeInfo, const std::vector<uint64_t>& shapeInfo)
    {
        std::cout << std::endl;
        EXPECT_EQ(dfxInfoSpace_, 46);
        EXPECT_EQ(tensorSizeInfo.size() + shapeInfo.size(), 46);
        for (size_t i = 0; i < tensorSizeInfo.size(); i++) {
            EXPECT_EQ(tensorSizeInfo[i], dfxInfoMem_[i]);
        }
        size_t shapeInfoOffset = tensorSizeInfo.size();
        for (size_t i = 0; i < shapeInfo.size(); i++) {
            EXPECT_EQ(shapeInfo[i], dfxInfoMem_[shapeInfoOffset + i]);
        }
        for (size_t i = 0; i < (tensorSizeInfo.size() + shapeInfo.size()); i++) {
            dfxInfoMem_[i] = 0;
        }
    }

    uint32_t dfxInfoSpace_{0};
    uint64_t dfxInfoMem_[1000] = {0};
};

class MultiDoLaunchNormalTest2AclrtStub : public AclrtStub {
public:
    aclError aclrtBinaryGetFunctionByEntry(aclrtBinHandle binHandle, uint64_t funcEntry, aclrtFuncHandle* funcHandle)
    {
        OP_LOGI("MultiDoLaunchNormalTest2AclrtStub aclrtBinaryGetFunctionByEntry start");
        EXPECT_EQ(binHandle, nullptr);
        EXPECT_EQ(funcEntry, 10020);
        *funcHandle = (void*)0x12341234;
        return ACL_SUCCESS;
    }

    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchNormalTest2AclrtStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 400);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);
        EXPECT_EQ(ptrArgs[1], input2_1);
        EXPECT_EQ(ptrArgs[2], input2_2);
        EXPECT_EQ(ptrArgs[3], nullptr);
        EXPECT_EQ(ptrArgs[4], nullptr);

        EXPECT_EQ(ptrArgs[6], output1);
        EXPECT_EQ(ptrArgs[7], output2_1);
        EXPECT_EQ(ptrArgs[8], output2_2);

        EXPECT_EQ(ptrArgs[9], outShape);

        EXPECT_EQ(ptrArgs[10], workspace1);
        EXPECT_EQ(ptrArgs[11], workspace2);

        EXPECT_EQ(ptrArgs[13], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 2);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 40);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 38 * 8);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 38 * 8);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }

        // check tiling data
        EXPECT_EQ(placeHolderArray[1].addrOffset, 96);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 112);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 112);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

class MultiDoLaunchNormalTest2CacheAclrtStub : public AclrtStub {
public:
    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchNormalTest2CacheAclrtStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 400);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);
        EXPECT_EQ(ptrArgs[1], input2_1);
        EXPECT_EQ(ptrArgs[2], input2_2);
        EXPECT_EQ(ptrArgs[3], nullptr);
        EXPECT_EQ(ptrArgs[4], nullptr);

        EXPECT_EQ(ptrArgs[6], output1);
        EXPECT_EQ(ptrArgs[7], output2_1);
        EXPECT_EQ(ptrArgs[8], output2_2);

        EXPECT_EQ(ptrArgs[9], outShape);

        EXPECT_EQ(ptrArgs[10], workspace1);
        EXPECT_EQ(ptrArgs[11], workspace2);

        EXPECT_EQ(ptrArgs[13], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 2);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 40);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 112);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 112);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }

        // check tiling data
        EXPECT_EQ(placeHolderArray[1].addrOffset, 96);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 208);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 208);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

// MultiDoLaunchNormalTest2: genPlaceholder_=true, hasDevPtrArg_=false;
static void MultiDoLaunchNormalTest2()
{
    OP_LOGI("Start to run UT MultiDoLaunchNormalTest2 -->");
    GetLauncherCtx().Reset();
    aclrtStream stream = 0;

    // creat OpKernelBin
    const char* p = std::getenv("ASCEND_OPP_PATH");
    EXPECT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(
        jsonPath, sizeof(jsonPath), sizeof(jsonPath),
        "%s/built-in/ /ai_core/tbe/kernel/ascend910/axpy/Axpy_233851a3505389e43928a8bba133a74d_high_performance.json",
        p);
    snprintf_s(binPath, sizeof(binPath), sizeof(binPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.o",
               p);
    uint32_t opType = op::OpTypeDict::ToOpType("QuantBatchMatmulV3");
    OpKernelBin kernelBin(opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, false, false);
    kernelBin.interCoreSync_ = false;
    kernelBin.genPlaceholder_ = true;
    kernelBin.hasDevPtrArg_ = false;
    kernelBin.isFatbin_ = true;
    kernelBin.currDevId_ = 0;
    auto f = [](void*& hdl) -> aclnnStatus {
        hdl = nullptr;
        return ACLNN_SUCCESS;
    };
    kernelBin.binHandle_[0].InitVar(f);

    // create input output workspace outputshape
    op::Shape selfShape{33, 15, 64};
    op::Shape outShape{33, 15, 64};
    op::Shape idxShape{33, 15, 64};
    op::Shape wsShape{32};

    // input
    int* ptr1 = new int;
    aclTensor tensor1(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr1);
    tensor1.SetFromWorkspace(false);
    int* ptr2 = new int;
    auto tensor2 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr2);
    int* ptr3 = new int;
    auto tensor3 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr3);
    aclTensor* tensor4 = nullptr;
    std::vector<int64_t> hostValue(10, 1);
    aclIntArray intArray(hostValue.data(), hostValue.size());
    aclTensor hostTensor(&intArray, op::DataType::DT_INT64);

    aclTensor* input1 = &tensor1;
    aclTensor* tensor2Ptr = tensor2.release();
    tensor2Ptr->SetFromWorkspace(false);
    aclTensor* tensor3Ptr = tensor3.release();
    tensor3Ptr->SetFromWorkspace(false);

    const aclTensor* inputTensors[3] = {tensor2Ptr, tensor3Ptr, tensor4};
    aclTensorList* input2 = aclCreateTensorList(inputTensors, 3);
    aclTensor* input3 = tensor4;
    aclTensorList* input4 = nullptr;
    aclTensor* input5 = &hostTensor;

    // output
    aclTensor* output1 = input1;
    aclTensorList* output2 = input2;
    aclTensor* output3 = input3;
    aclTensorList* output4 = input4;

    // workspace
    int* workspacePtr = new int;
    auto tensor5 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor5Ptr = tensor5.release();
    tensor5Ptr->SetFromWorkspace(true);
    tensor5Ptr->SetWorkspaceOffset(0);
    auto tensor6 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor6Ptr = tensor6.release();
    tensor6Ptr->SetFromWorkspace(true);
    tensor6Ptr->SetWorkspaceOffset(512);
    const aclTensor* workspaceTensors[2] = {tensor5Ptr, tensor6Ptr};
    aclTensorList* workspace1 = aclCreateTensorList(workspaceTensors, 2);

    // outshape
    aclTensor* outshapeTensor = input1;

    auto input = OP_INPUT(input1, input2, input3, input4, input5);
    auto output = OP_OUTPUT(output1, output2, output3, output4);
    auto outshape = OP_OUTSHAPE(outshapeTensor, 0);

    auto ctx = op::MakeOpArgContext(input, output, outshape);
    ctx->AppendOpWorkspaceArg(workspace1);

    // init cache
    InitExecutorCacheThreadLocal();
    auto in = std::make_tuple(input1, input2, input3, input4, input5);
    auto out = std::make_tuple(output1, output2, output3, output4, outshapeTensor);
    CalculateHashKey(in);
    CalculateHashKey(out);

    // init tiling res
    TilingCtxOutput tilingOutput{};

    op::internal::ExpandableRtsArgBuffer buffer;
    buffer.Init(TEST_LAUNCH_ARG_INIT_CAP, TEST_TILING_HOST_DATA_INIT_CAP);
    int64_t* tilingDataData = static_cast<int64_t*>(buffer.GetTilingDataAddr());
    for (size_t i = 0; i < 21; i++) {
        tilingDataData[i] = i;
    }
    op::internal::TilingData* tilingData = buffer.GetTilingDataPtr();
    tilingData->data_ = buffer.GetTilingDataAddr();
    tilingData->data_size_ = sizeof(size_t) * 21;
    tilingData->capacity_ = TEST_TILING_HOST_DATA_INIT_CAP;

    uint64_t tilingKey = 10020;
    int64_t numBlocks = 16;
    uint8_t scheduleMode = 1;
    uint32_t dynUBufSize = 888;

    tilingOutput.tilingKey_ = &tilingKey;
    tilingOutput.numBlocks_ = &numBlocks;
    tilingOutput.tilingData_ = tilingData;
    tilingOutput.scheduleMode_ = &scheduleMode;
    tilingOutput.dynUBufSize_ = &dynUBufSize;
    tilingOutput.rtsArgBuffer_ = &buffer;
    buffer.RegisterOutputTilingDataPtr(&tilingOutput.tilingData_);

    // run launch
    MultiDoLaunchNormalTest2AclrtStub aclrtStub;
    aclrtStub.input1 = ptr1;
    aclrtStub.input2_1 = ptr2;
    aclrtStub.input2_2 = ptr3;
    aclrtStub.output1 = ptr1;
    aclrtStub.output2_1 = ptr2;
    aclrtStub.output2_2 = ptr3;
    aclrtStub.outShape = ptr1;
    aclrtStub.workspace1 = workspacePtr;
    aclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    aclrtStub.overflow = (void*)0x005;

    AclrtStub::GetInstance()->Install(&aclrtStub);
    MultiDoLaunchNormalTest2DumpStub dumpStub;
    Adx::DumpStub::GetInstance()->Install(&dumpStub);

    std::vector<int32_t> tensorOffset;
    auto opExecCache = new OpExecCache();
    opExecCache->hashKey_ = 1;
    opExecCache->SetCacheBuf(GetCacheBuf());
    GetOpCacheContext().SetOpCache(opExecCache);
    auto rc = kernelBin.DoLaunch(&tilingOutput, stream, false, ctx, tensorOffset);

    for (int32_t i = 0; i < 12; i++) {
        EXPECT_EQ(tensorOffset[i], i);
    }

    const std::vector<uint64_t> tensorSizeInfo = {63360, 63360, 63360, 0,     0,     96,
                                                  63360, 63360, 63360, 63360, 63360, 63360};
    const std::vector<uint64_t> shapeInfo = {3,  33, 15, 64, 3,  33, 15, 64, 3,  33, 15, 64, 1,  10, 3,  33, 15,
                                             64, 3,  33, 15, 64, 3,  33, 15, 64, 3,  33, 15, 64, 3,  33, 15, 64};
    dumpStub.CheckDFXInfoDump(tensorSizeInfo, shapeInfo);

    AclrtStub::GetInstance()->UnInstall();

    MultiDoLaunchNormalTest2CacheAclrtStub cacheAclrtStub;
    cacheAclrtStub.input1 = ptr1;
    cacheAclrtStub.input2_1 = ptr2;
    cacheAclrtStub.input2_2 = ptr3;
    cacheAclrtStub.output1 = ptr1;
    cacheAclrtStub.output2_1 = ptr2;
    cacheAclrtStub.output2_2 = ptr3;
    cacheAclrtStub.outShape = ptr1;
    cacheAclrtStub.workspace1 = workspacePtr;
    cacheAclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    cacheAclrtStub.overflow = (void*)0x005;
    AclrtStub::GetInstance()->Install(&cacheAclrtStub);

    OpExecCacheWrap* cacheWrap = CreateCacheWrap(opExecCache);
    cacheWrap->Run(workspacePtr, stream);

    AclrtStub::GetInstance()->UnInstall();
    Adx::DumpStub::GetInstance()->UnInstall();

    // tear down
    delete ptr1;
    delete ptr2;
    delete ptr3;
    delete workspacePtr;
    delete opExecCache;
    delete cacheWrap;
    aclDestroyTensorList(input2);
    aclDestroyTensorList(workspace1);
}

class MultiDoLaunchNormalTest3DumpStub : public Adx::DumpStub {
public:
    void* AdumpGetDFXInfoAddrForDynamic(uint32_t space, uint64_t& atomicIndex)
    {
        dfxInfoSpace_ = space;
        atomicIndex = 666;
        return (void*)dfxInfoMem_;
    }

    void CheckDFXInfoDump(const std::vector<uint64_t>& tensorSizeInfo, const std::vector<uint64_t>& shapeInfo)
    {
        std::cout << std::endl;
        EXPECT_EQ(dfxInfoSpace_, 26);
        EXPECT_EQ(tensorSizeInfo.size() + shapeInfo.size(), 26);
        for (size_t i = 0; i < tensorSizeInfo.size(); i++) {
            EXPECT_EQ(tensorSizeInfo[i], dfxInfoMem_[i]);
        }
        size_t shapeInfoOffset = tensorSizeInfo.size();
        for (size_t i = 0; i < shapeInfo.size(); i++) {
            EXPECT_EQ(shapeInfo[i], dfxInfoMem_[shapeInfoOffset + i]);
        }
        for (size_t i = 0; i < (tensorSizeInfo.size() + shapeInfo.size()); i++) {
            dfxInfoMem_[i] = 0;
        }
    }

    uint32_t dfxInfoSpace_{0};
    uint64_t dfxInfoMem_[1000] = {0};
};

class MultiDoLaunchNormalTest3AclrtStub : public AclrtStub {
public:
    aclError aclrtBinaryGetFunctionByEntry(aclrtBinHandle binHandle, uint64_t funcEntry, aclrtFuncHandle* funcHandle)
    {
        OP_LOGI("MultiDoLaunchNormalTest3AclrtStub aclrtBinaryGetFunctionByEntry start");
        EXPECT_EQ(binHandle, nullptr);
        EXPECT_EQ(funcEntry, 10020);
        *funcHandle = (void*)0x12341234;
        return ACL_SUCCESS;
    }

    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchNormalTest3AclrtStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 624);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);

        EXPECT_EQ(ptrArgs[3], output1);

        EXPECT_EQ(ptrArgs[5], outShape);

        EXPECT_EQ(ptrArgs[6], workspace1);
        EXPECT_EQ(ptrArgs[7], workspace2);

        EXPECT_EQ(ptrArgs[9], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 4);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 8);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 272);
        ptrArgs = reinterpret_cast<void**>(hostArgs + 272);
        int64_t shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        EXPECT_EQ(placeHolderArray[1].addrOffset, 16);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 400);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 400);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }

        EXPECT_EQ(placeHolderArray[2].addrOffset, 32);
        EXPECT_EQ(placeHolderArray[2].dataOffset, 496);
        ptrArgs = reinterpret_cast<void**>(hostArgs + 496);
        shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        // check tiling data
        EXPECT_EQ(placeHolderArray[3].addrOffset, 64);
        EXPECT_EQ(placeHolderArray[3].dataOffset, 80);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 80);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

class MultiDoLaunchNormalTest3CacheAclrtStub : public AclrtStub {
public:
    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchNormalTest3CacheRuntimeStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 624);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);

        EXPECT_EQ(ptrArgs[3], output1);

        EXPECT_EQ(ptrArgs[5], outShape);

        EXPECT_EQ(ptrArgs[6], workspace1);
        EXPECT_EQ(ptrArgs[7], workspace2);

        EXPECT_EQ(ptrArgs[9], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 4);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 8);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 80);
        ptrArgs = reinterpret_cast<void**>(hostArgs + 80);
        int64_t shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        EXPECT_EQ(placeHolderArray[1].addrOffset, 16);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 208);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 208);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }

        EXPECT_EQ(placeHolderArray[2].addrOffset, 32);
        EXPECT_EQ(placeHolderArray[2].dataOffset, 304);
        ptrArgs = reinterpret_cast<void**>((hostArgs) + 304);
        shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        // check tiling data
        EXPECT_EQ(placeHolderArray[3].addrOffset, 64);
        EXPECT_EQ(placeHolderArray[3].dataOffset, 432);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 432);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

// MultiDoLaunchNormalTest3: genPlaceholder_=false, hasDevPtrArg_=true;
static void MultiDoLaunchNormalTest3()
{
    OP_LOGI("Start to run UT MultiDoLaunchNormalTest3 -->");
    GetLauncherCtx().Reset();
    aclrtStream stream = 0;

    // creat OpKernelBin
    const char* p = std::getenv("ASCEND_OPP_PATH");
    EXPECT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(jsonPath, sizeof(jsonPath), sizeof(jsonPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.json",
               p);
    snprintf_s(binPath, sizeof(binPath), sizeof(binPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.o",
               p);
    uint32_t opType = op::OpTypeDict::ToOpType("QuantBatchMatmulV3");
    OpKernelBin kernelBin(opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, false, false);
    kernelBin.interCoreSync_ = false;
    kernelBin.genPlaceholder_ = false;
    kernelBin.hasDevPtrArg_ = true;
    kernelBin.isFatbin_ = true;
    kernelBin.currDevId_ = 0;
    auto f = [](void*& hdl) -> aclnnStatus {
        hdl = nullptr;
        return ACLNN_SUCCESS;
    };
    kernelBin.binHandle_[0].InitVar(f);

    // create input output workspace outputshape
    op::Shape selfShape{33, 15, 64};
    op::Shape outShape{33, 15, 64};
    op::Shape idxShape{33, 15, 64};
    op::Shape wsShape{32};

    // input
    int* ptr1 = new int;
    aclTensor tensor1(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr1);
    tensor1.SetFromWorkspace(false);
    int* ptr2 = new int;
    auto tensor2 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr2);
    int* ptr3 = new int;
    auto tensor3 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr3);
    aclTensor* tensor4 = nullptr;
    std::vector<int64_t> hostValue(10, 1);
    aclIntArray intArray(hostValue.data(), hostValue.size());
    aclTensor hostTensor(&intArray, op::DataType::DT_INT64);

    aclTensor* input1 = &tensor1;
    aclTensor* tensor2Ptr = tensor2.release();
    tensor2Ptr->SetFromWorkspace(false);
    aclTensor* tensor3Ptr = tensor3.release();
    tensor3Ptr->SetFromWorkspace(false);

    const aclTensor* inputTensors[3] = {tensor2Ptr, tensor3Ptr, tensor4};
    aclTensorList* input2 = aclCreateTensorList(inputTensors, 3);
    aclTensor* input3 = tensor4;
    aclTensorList* input4 = nullptr;
    aclTensor* input5 = &hostTensor;

    // output
    aclTensor* output1 = input1;
    aclTensorList* output2 = input2;
    aclTensor* output3 = input3;
    aclTensorList* output4 = input4;

    // workspace
    int* workspacePtr = new int;
    auto tensor5 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor5Ptr = tensor5.release();
    tensor5Ptr->SetFromWorkspace(true);
    tensor5Ptr->SetWorkspaceOffset(0);
    auto tensor6 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor6Ptr = tensor6.release();
    tensor6Ptr->SetFromWorkspace(true);
    tensor6Ptr->SetWorkspaceOffset(512);
    const aclTensor* workspaceTensors[2] = {tensor5Ptr, tensor6Ptr};
    aclTensorList* workspace1 = aclCreateTensorList(workspaceTensors, 2);

    // outshape
    aclTensor* outshapeTensor = input1;

    auto input = OP_INPUT(input1, input2, input3, input4, input5);
    auto output = OP_OUTPUT(output1, output2, output3, output4);
    auto outshape = OP_OUTSHAPE(outshapeTensor, 0);

    auto ctx = op::MakeOpArgContext(input, output, outshape);
    ctx->AppendOpWorkspaceArg(workspace1);

    // init cache
    InitExecutorCacheThreadLocal();
    auto in = std::make_tuple(input1, input2, input3, input4, input5);
    auto out = std::make_tuple(output1, output2, output3, output4, outshapeTensor);
    CalculateHashKey(in);
    CalculateHashKey(out);

    // init tiling res
    TilingCtxOutput tilingOutput{};

    op::internal::ExpandableRtsArgBuffer buffer;
    // launchArgCap=32 < 64 触发 launch arg 扩容
    // tilingHostDataCap=200: tilingData(168) 不扩容，AppendDevicePtrArg 阶段(168+104=272>200) 触发扩容
    buffer.Init(32, 200);
    int64_t* tilingDataData = static_cast<int64_t*>(buffer.GetTilingDataAddr());
    for (size_t i = 0; i < 21; i++) {
        tilingDataData[i] = i;
    }
    op::internal::TilingData* tilingData = buffer.GetTilingDataPtr();
    tilingData->data_ = buffer.GetTilingDataAddr();
    tilingData->data_size_ = sizeof(size_t) * 21;
    tilingData->capacity_ = TEST_TILING_HOST_DATA_INIT_CAP;

    uint64_t tilingKey = 10020;
    int64_t numBlocks = 16;
    uint8_t scheduleMode = 1;
    uint32_t dynUBufSize = 888;

    tilingOutput.tilingKey_ = &tilingKey;
    tilingOutput.numBlocks_ = &numBlocks;
    tilingOutput.tilingData_ = tilingData;
    tilingOutput.scheduleMode_ = &scheduleMode;
    tilingOutput.dynUBufSize_ = &dynUBufSize;
    tilingOutput.rtsArgBuffer_ = &buffer;
    buffer.RegisterOutputTilingDataPtr(&tilingOutput.tilingData_);

    // run launch
    MultiDoLaunchNormalTest3AclrtStub aclrtStub;
    aclrtStub.input1 = ptr1;
    aclrtStub.input2_1 = ptr2;
    aclrtStub.input2_2 = ptr3;
    aclrtStub.output1 = ptr1;
    aclrtStub.output2_1 = ptr2;
    aclrtStub.output2_2 = ptr3;
    aclrtStub.outShape = ptr1;
    aclrtStub.workspace1 = workspacePtr;
    aclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    aclrtStub.overflow = (void*)0x005;

    AclrtStub::GetInstance()->Install(&aclrtStub);
    MultiDoLaunchNormalTest3DumpStub dumpStub;
    Adx::DumpStub::GetInstance()->Install(&dumpStub);

    std::vector<int32_t> tensorOffset;
    auto opExecCache = new OpExecCache();
    opExecCache->hashKey_ = 1;
    opExecCache->SetCacheBuf(GetCacheBuf());
    GetOpCacheContext().SetOpCache(opExecCache);
    auto rc = kernelBin.DoLaunch(&tilingOutput, stream, false, ctx, tensorOffset);

    EXPECT_EQ(tensorOffset[0], 0);
    EXPECT_EQ(tensorOffset[1], 44);
    EXPECT_EQ(tensorOffset[2], 45);
    EXPECT_EQ(tensorOffset[3], 46);
    EXPECT_EQ(tensorOffset[4], 2);
    EXPECT_EQ(tensorOffset[5], 3);
    EXPECT_EQ(tensorOffset[6], 72);
    EXPECT_EQ(tensorOffset[7], 73);
    EXPECT_EQ(tensorOffset[8], 74);
    EXPECT_EQ(tensorOffset[9], 5);
    EXPECT_EQ(tensorOffset[10], 6);
    EXPECT_EQ(tensorOffset[11], 7);

    const std::vector<uint64_t> tensorSizeInfo = {63360, 80, 96, 63360, 80, 63360, 63360, 63360};
    const std::vector<uint64_t> shapeInfo = {3, 33, 15, 64, 1, 10, 3, 33, 15, 64, 3, 33, 15, 64, 3, 33, 15, 64};
    dumpStub.CheckDFXInfoDump(tensorSizeInfo, shapeInfo);

    AclrtStub::GetInstance()->UnInstall();

    MultiDoLaunchNormalTest3CacheAclrtStub cacheAclrtStub;
    cacheAclrtStub.input1 = ptr1;
    cacheAclrtStub.input2_1 = ptr2;
    cacheAclrtStub.input2_2 = ptr3;
    cacheAclrtStub.output1 = ptr1;
    cacheAclrtStub.output2_1 = ptr2;
    cacheAclrtStub.output2_2 = ptr3;
    cacheAclrtStub.outShape = ptr1;
    cacheAclrtStub.workspace1 = workspacePtr;
    cacheAclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    cacheAclrtStub.overflow = (void*)0x005;
    AclrtStub::GetInstance()->Install(&cacheAclrtStub);

    OpExecCacheWrap* cacheWrap = CreateCacheWrap(opExecCache);
    cacheWrap->Run(workspacePtr, stream);

    AclrtStub::GetInstance()->UnInstall();
    Adx::DumpStub::GetInstance()->UnInstall();

    // tear down
    delete ptr1;
    delete ptr2;
    delete ptr3;
    delete workspacePtr;
    delete opExecCache;
    delete cacheWrap;
    aclDestroyTensorList(input2);
    aclDestroyTensorList(workspace1);
}

class MultiDoLaunchNormalTest4DumpStub : public Adx::DumpStub {
public:
    void* AdumpGetDFXInfoAddrForDynamic(uint32_t space, uint64_t& atomicIndex)
    {
        dfxInfoSpace_ = space;
        atomicIndex = 666;
        return (void*)dfxInfoMem_;
    }

    void CheckDFXInfoDump(const std::vector<uint64_t>& tensorSizeInfo, const std::vector<uint64_t>& shapeInfo)
    {
        std::cout << std::endl;
        EXPECT_EQ(dfxInfoSpace_, 27);
        EXPECT_EQ(tensorSizeInfo.size() + shapeInfo.size(), 27);
        for (size_t i = 0; i < tensorSizeInfo.size(); i++) {
            EXPECT_EQ(tensorSizeInfo[i], dfxInfoMem_[i]);
        }
        size_t shapeInfoOffset = tensorSizeInfo.size();
        for (size_t i = 0; i < shapeInfo.size(); i++) {
            EXPECT_EQ(shapeInfo[i], dfxInfoMem_[shapeInfoOffset + i]);
        }
        for (size_t i = 0; i < (tensorSizeInfo.size() + shapeInfo.size()); i++) {
            dfxInfoMem_[i] = 0;
        }
    }

    uint32_t dfxInfoSpace_{0};
    uint64_t dfxInfoMem_[1000] = {0};
};

class MultiDoLaunchNormalTest4AclrtStub : public AclrtStub {
public:
    aclError aclrtBinaryGetFunctionByEntry(aclrtBinHandle binHandle, uint64_t funcEntry, aclrtFuncHandle* funcHandle)
    {
        OP_LOGI("MultiDoLaunchNormalTest4AclrtStub aclrtBinaryGetFunctionByEntry start");
        EXPECT_EQ(binHandle, nullptr);
        EXPECT_EQ(funcEntry, 10020);
        *funcHandle = (void*)0x12341234;
        return ACL_SUCCESS;
    }

    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchNormalTest4AclrtStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 632);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);
        EXPECT_EQ(ptrArgs[2], nullptr);

        EXPECT_EQ(ptrArgs[4], output1);

        EXPECT_EQ(ptrArgs[6], outShape);

        EXPECT_EQ(ptrArgs[7], workspace1);
        EXPECT_EQ(ptrArgs[8], workspace2);

        EXPECT_EQ(ptrArgs[10], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 4);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 8);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 280);
        ptrArgs = reinterpret_cast<void**>(hostArgs + 280);
        int64_t shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        EXPECT_EQ(placeHolderArray[1].addrOffset, 24);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 408);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 408);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }

        EXPECT_EQ(placeHolderArray[2].addrOffset, 40);
        EXPECT_EQ(placeHolderArray[2].dataOffset, 504);
        ptrArgs = reinterpret_cast<void**>(hostArgs + 504);
        shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        // check tiling data
        EXPECT_EQ(placeHolderArray[3].addrOffset, 72);
        EXPECT_EQ(placeHolderArray[3].dataOffset, 88);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 88);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

class MultiDoLaunchNormalTest4CacheAclrtStub : public AclrtStub {
public:
    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchAlignTestCacheAclrtStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 632);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);
        EXPECT_EQ(ptrArgs[2], nullptr);

        EXPECT_EQ(ptrArgs[4], output1);

        EXPECT_EQ(ptrArgs[6], outShape);

        EXPECT_EQ(ptrArgs[7], workspace1);
        EXPECT_EQ(ptrArgs[8], workspace2);

        EXPECT_EQ(ptrArgs[10], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 4);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 8);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 88);
        ptrArgs = reinterpret_cast<void**>(hostArgs + 88);
        int64_t shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], input2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        EXPECT_EQ(placeHolderArray[1].addrOffset, 24);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 216);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 216);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }

        EXPECT_EQ(placeHolderArray[2].addrOffset, 40);
        EXPECT_EQ(placeHolderArray[2].dataOffset, 312);
        ptrArgs = reinterpret_cast<void**>(hostArgs + 312);
        shapeOffset = reinterpret_cast<int64_t>(ptrArgs[0]) / sizeof(void*);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_1);
        EXPECT_EQ(ptrArgs[shapeOffset++], output2_2);
        EXPECT_EQ(ptrArgs[shapeOffset], nullptr);

        // check tiling data
        EXPECT_EQ(placeHolderArray[3].addrOffset, 72);
        EXPECT_EQ(placeHolderArray[3].dataOffset, 440);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 440);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

// MultiDoLaunchNormalTest4: genPlaceholder_=true, hasDevPtrArg_=true;
static void MultiDoLaunchNormalTest4()
{
    OP_LOGI("Start to run UT MultiDoLaunchNormalTest4 -->");
    GetLauncherCtx().Reset();
    aclrtStream stream = 0;

    // creat OpKernelBin
    const char* p = std::getenv("ASCEND_OPP_PATH");
    EXPECT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(jsonPath, sizeof(jsonPath), sizeof(jsonPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.json",
               p);
    snprintf_s(binPath, sizeof(binPath), sizeof(binPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.o",
               p);
    uint32_t opType = op::OpTypeDict::ToOpType("QuantBatchMatmulV3");
    OpKernelBin kernelBin(opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, false, false);
    kernelBin.interCoreSync_ = false;
    kernelBin.genPlaceholder_ = true;
    kernelBin.hasDevPtrArg_ = true;
    kernelBin.isFatbin_ = true;
    kernelBin.currDevId_ = 0;
    auto f = [](void*& hdl) -> aclnnStatus {
        hdl = nullptr;
        return ACLNN_SUCCESS;
    };
    kernelBin.binHandle_[0].InitVar(f);

    // create input output workspace outputshape
    op::Shape selfShape{33, 15, 64};
    op::Shape outShape{33, 15, 64};
    op::Shape idxShape{33, 15, 64};
    op::Shape wsShape{32};

    // input
    int* ptr1 = new int;
    aclTensor tensor1(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr1);
    tensor1.SetFromWorkspace(false);
    int* ptr2 = new int;
    auto tensor2 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr2);
    int* ptr3 = new int;
    auto tensor3 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr3);
    aclTensor* tensor4 = nullptr;
    std::vector<int64_t> hostValue(10, 1);
    aclIntArray intArray(hostValue.data(), hostValue.size());
    aclTensor hostTensor(&intArray, op::DataType::DT_INT64);

    aclTensor* input1 = &tensor1;
    aclTensor* tensor2Ptr = tensor2.release();
    tensor2Ptr->SetFromWorkspace(false);
    aclTensor* tensor3Ptr = tensor3.release();
    tensor3Ptr->SetFromWorkspace(false);

    const aclTensor* inputTensors[3] = {tensor2Ptr, tensor3Ptr, tensor4};
    aclTensorList* input2 = aclCreateTensorList(inputTensors, 3);
    aclTensor* input3 = tensor4;
    aclTensorList* input4 = nullptr;
    aclTensor* input5 = &hostTensor;

    // output
    aclTensor* output1 = input1;
    aclTensorList* output2 = input2;
    aclTensor* output3 = input3;
    aclTensorList* output4 = input4;

    // workspace
    int* workspacePtr = new int;
    auto tensor5 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor5Ptr = tensor5.release();
    tensor5Ptr->SetFromWorkspace(true);
    tensor5Ptr->SetWorkspaceOffset(0);
    auto tensor6 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor6Ptr = tensor6.release();
    tensor6Ptr->SetFromWorkspace(true);
    tensor6Ptr->SetWorkspaceOffset(512);
    const aclTensor* workspaceTensors[2] = {tensor5Ptr, tensor6Ptr};
    aclTensorList* workspace1 = aclCreateTensorList(workspaceTensors, 2);

    // outshape
    aclTensor* outshapeTensor = input1;

    auto input = OP_INPUT(input1, input2, input3, input4, input5);
    auto output = OP_OUTPUT(output1, output2, output3, output4);
    auto outshape = OP_OUTSHAPE(outshapeTensor, 0);

    auto ctx = op::MakeOpArgContext(input, output, outshape);
    ctx->AppendOpWorkspaceArg(workspace1);

    // init cache
    InitExecutorCacheThreadLocal();
    auto in = std::make_tuple(input1, input2, input3, input4, input5);
    auto out = std::make_tuple(output1, output2, output3, output4, outshapeTensor);
    CalculateHashKey(in);
    CalculateHashKey(out);

    // init tiling res
    TilingCtxOutput tilingOutput{};

    op::internal::ExpandableRtsArgBuffer buffer;
    buffer.Init(TEST_LAUNCH_ARG_INIT_CAP, TEST_TILING_HOST_DATA_INIT_CAP);
    int64_t* tilingDataData = static_cast<int64_t*>(buffer.GetTilingDataAddr());
    for (size_t i = 0; i < 21; i++) {
        tilingDataData[i] = i;
    }
    op::internal::TilingData* tilingData = buffer.GetTilingDataPtr();
    tilingData->data_ = buffer.GetTilingDataAddr();
    tilingData->data_size_ = sizeof(size_t) * 21;
    tilingData->capacity_ = TEST_TILING_HOST_DATA_INIT_CAP;

    uint64_t tilingKey = 10020;
    int64_t numBlocks = 16;
    uint8_t scheduleMode = 1;
    uint32_t dynUBufSize = 888;

    tilingOutput.tilingKey_ = &tilingKey;
    tilingOutput.numBlocks_ = &numBlocks;
    tilingOutput.tilingData_ = tilingData;
    tilingOutput.scheduleMode_ = &scheduleMode;
    tilingOutput.dynUBufSize_ = &dynUBufSize;
    tilingOutput.rtsArgBuffer_ = &buffer;
    buffer.RegisterOutputTilingDataPtr(&tilingOutput.tilingData_);

    // run launch
    MultiDoLaunchNormalTest4AclrtStub aclrtStub;
    aclrtStub.input1 = ptr1;
    aclrtStub.input2_1 = ptr2;
    aclrtStub.input2_2 = ptr3;
    aclrtStub.output1 = ptr1;
    aclrtStub.output2_1 = ptr2;
    aclrtStub.output2_2 = ptr3;
    aclrtStub.outShape = ptr1;
    aclrtStub.workspace1 = workspacePtr;
    aclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    aclrtStub.overflow = (void*)0x005;

    AclrtStub::GetInstance()->Install(&aclrtStub);
    MultiDoLaunchNormalTest4DumpStub dumpStub;
    Adx::DumpStub::GetInstance()->Install(&dumpStub);

    std::vector<int32_t> tensorOffset;
    auto opExecCache = new OpExecCache();
    opExecCache->hashKey_ = 1;
    opExecCache->SetCacheBuf(GetCacheBuf());
    GetOpCacheContext().SetOpCache(opExecCache);
    auto rc = kernelBin.DoLaunch(&tilingOutput, stream, false, ctx, tensorOffset);

    EXPECT_EQ(tensorOffset[0], 0);
    EXPECT_EQ(tensorOffset[1], 45);
    EXPECT_EQ(tensorOffset[2], 46);
    EXPECT_EQ(tensorOffset[3], 47);
    EXPECT_EQ(tensorOffset[4], 2);
    EXPECT_EQ(tensorOffset[5], 3);
    EXPECT_EQ(tensorOffset[6], 4);
    EXPECT_EQ(tensorOffset[7], 73);
    EXPECT_EQ(tensorOffset[8], 74);
    EXPECT_EQ(tensorOffset[9], 75);
    EXPECT_EQ(tensorOffset[10], 6);
    EXPECT_EQ(tensorOffset[11], 7);
    EXPECT_EQ(tensorOffset[12], 8);

    const std::vector<uint64_t> tensorSizeInfo = {63360, 80, 0, 96, 63360, 80, 63360, 63360, 63360};
    const std::vector<uint64_t> shapeInfo = {3, 33, 15, 64, 1, 10, 3, 33, 15, 64, 3, 33, 15, 64, 3, 33, 15, 64};
    dumpStub.CheckDFXInfoDump(tensorSizeInfo, shapeInfo);
    AclrtStub::GetInstance()->UnInstall();

    MultiDoLaunchNormalTest4CacheAclrtStub cacheAclrtStub;
    cacheAclrtStub.input1 = ptr1;
    cacheAclrtStub.input2_1 = ptr2;
    cacheAclrtStub.input2_2 = ptr3;
    cacheAclrtStub.output1 = ptr1;
    cacheAclrtStub.output2_1 = ptr2;
    cacheAclrtStub.output2_2 = ptr3;
    cacheAclrtStub.outShape = ptr1;
    cacheAclrtStub.workspace1 = workspacePtr;
    cacheAclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    cacheAclrtStub.overflow = (void*)0x005;
    AclrtStub::GetInstance()->Install(&cacheAclrtStub);

    OpExecCacheWrap* cacheWrap = CreateCacheWrap(opExecCache);
    cacheWrap->Run(workspacePtr, stream);

    AclrtStub::GetInstance()->UnInstall();
    Adx::DumpStub::GetInstance()->UnInstall();

    // tear down
    delete ptr1;
    delete ptr2;
    delete ptr3;
    delete workspacePtr;
    delete opExecCache;
    delete cacheWrap;
    aclDestroyTensorList(input2);
    aclDestroyTensorList(workspace1);
}

class MultiDoLaunchAlignTestDumpStub : public Adx::DumpStub {
public:
    void* AdumpGetDFXInfoAddrForStatic(uint32_t space, uint64_t& atomicIndex)
    {
        dfxInfoSpace_ = space;
        atomicIndex = 666;
        return (void*)dfxInfoMem_;
    }

    void CheckDFXInfoDump(const std::vector<uint64_t>& tensorSizeInfo, const std::vector<uint64_t>& shapeInfo)
    {
        std::cout << std::endl;
        EXPECT_EQ(dfxInfoSpace_, 47);
        EXPECT_EQ(tensorSizeInfo.size() + shapeInfo.size(), 47);
        for (size_t i = 0; i < tensorSizeInfo.size(); i++) {
            EXPECT_EQ(tensorSizeInfo[i], dfxInfoMem_[i]);
        }
        size_t shapeInfoOffset = tensorSizeInfo.size();
        for (size_t i = 0; i < shapeInfo.size(); i++) {
            EXPECT_EQ(shapeInfo[i], dfxInfoMem_[shapeInfoOffset + i]);
        }
        for (size_t i = 0; i < (tensorSizeInfo.size() + shapeInfo.size()); i++) {
            dfxInfoMem_[i] = 0;
        }
    }

    uint32_t dfxInfoSpace_{0};
    uint64_t dfxInfoMem_[1000] = {0};
};

class MultiDoLaunchAlignTestAclrtStub : public AclrtStub {
public:
    aclError aclrtBinaryGetFunctionByEntry(aclrtBinHandle binHandle, uint64_t funcEntry, aclrtFuncHandle* funcHandle)
    {
        OP_LOGI("MultiDoLaunchAlignTestAclrtStub aclrtBinaryGetFunctionByEntry start");
        EXPECT_EQ(binHandle, nullptr);
        EXPECT_EQ(funcEntry, 10020);
        *funcHandle = (void*)0x12341234;
        return ACL_SUCCESS;
    }

    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchAlignTestAclrtStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 424);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);
        EXPECT_EQ(ptrArgs[1], input2_1);
        EXPECT_EQ(ptrArgs[2], input2_2);

        EXPECT_EQ(ptrArgs[5], output1);
        EXPECT_EQ(ptrArgs[6], output2_1);
        EXPECT_EQ(ptrArgs[7], output2_2);

        EXPECT_EQ(ptrArgs[8], outShape);

        EXPECT_EQ(ptrArgs[9], workspace1);
        EXPECT_EQ(ptrArgs[10], workspace2);

        EXPECT_EQ(ptrArgs[12], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 3);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 24);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 296);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 296);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }
        for (int64_t i = 10; i < 12; i++) {
            EXPECT_EQ(hostVal[i], 0);
        }

        EXPECT_EQ(placeHolderArray[1].addrOffset, 32);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 392);
        float* hostVal2 = reinterpret_cast<float*>(reinterpret_cast<char*>(hostArgs) + 392);
        EXPECT_FLOAT_EQ(*hostVal2, 3.2);

        // check tiling data
        EXPECT_EQ(placeHolderArray[2].addrOffset, 88);
        EXPECT_EQ(placeHolderArray[2].dataOffset, 104);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 104);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }
        EXPECT_EQ(tilingVal[21], 666);
        EXPECT_EQ(tilingVal[22], 0);
        EXPECT_EQ(tilingVal[23], 0);

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* input2_3;
    void* input3;
    void* input4;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* output2_3;
    void* output3;
    void* output4;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

class MultiDoLaunchAlignTestCacheAclrtStub : public AclrtStub {
public:
    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        OP_LOGI("MultiDoLaunchAlignTestCacheAclrtStub aclrtLaunchKernelWithHostArgs start");
        // check rts params
        EXPECT_EQ(funcHandle, (void*)0x12341234);
        EXPECT_EQ(blockDim, 16);
        EXPECT_EQ(stream, nullptr);
        EXPECT_EQ(argsSize, 424);

        EXPECT_NE(cfg, nullptr);
        EXPECT_TRUE(CheckRtKernelLaunchCfgSchemMode(cfg, 1));
        EXPECT_TRUE(CheckRtKernelLaunchCfgLocalMemSize(cfg, 888));

        // check ptr
        void** ptrArgs = reinterpret_cast<void**>(hostArgs);
        EXPECT_EQ(ptrArgs[0], input1);
        EXPECT_EQ(ptrArgs[1], input2_1);
        EXPECT_EQ(ptrArgs[2], input2_2);

        EXPECT_EQ(ptrArgs[5], output1);
        EXPECT_EQ(ptrArgs[6], output2_1);
        EXPECT_EQ(ptrArgs[7], output2_2);

        EXPECT_EQ(ptrArgs[8], outShape);

        EXPECT_EQ(ptrArgs[9], workspace1);
        EXPECT_EQ(ptrArgs[10], workspace2);

        EXPECT_EQ(ptrArgs[12], overflow);

        // check host value
        EXPECT_NE(placeHolderArray, nullptr);
        EXPECT_EQ(placeHolderNum, 3);

        EXPECT_EQ(placeHolderArray[0].addrOffset, 24);
        EXPECT_EQ(placeHolderArray[0].dataOffset, 104);
        int64_t* hostVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 104);
        for (int64_t i = 0; i < 10; i++) {
            EXPECT_EQ(hostVal[i], 1);
        }
        for (int64_t i = 10; i < 12; i++) {
            EXPECT_EQ(hostVal[i], 0);
        }

        EXPECT_EQ(placeHolderArray[1].addrOffset, 32);
        EXPECT_EQ(placeHolderArray[1].dataOffset, 200);
        float* hostVal2 = reinterpret_cast<float*>(reinterpret_cast<char*>(hostArgs) + 200);
        EXPECT_FLOAT_EQ(*hostVal2, 3.2);

        // check tiling data
        EXPECT_EQ(placeHolderArray[2].addrOffset, 88);
        EXPECT_EQ(placeHolderArray[2].dataOffset, 232);
        int64_t* tilingVal = reinterpret_cast<int64_t*>(reinterpret_cast<char*>(hostArgs) + 232);
        for (int64_t i = 0; i < 21; i++) {
            EXPECT_EQ(tilingVal[i], i);
        }
        EXPECT_EQ(tilingVal[21], 666);
        EXPECT_EQ(tilingVal[22], 0);
        EXPECT_EQ(tilingVal[23], 0);

        return ACL_SUCCESS;
    }

    void* input1;
    void* input2_1;
    void* input2_2;
    void* input2_3;
    void* input3;
    void* input4;
    void* output1;
    void* output2_1;
    void* output2_2;
    void* output2_3;
    void* output3;
    void* output4;
    void* outShape;
    void* workspace1;
    void* workspace2;
    void* overflow;
};

// MultiDoLaunchAlignTest: genPlaceholder_=false, hasDevPtrArg_=false;
static void MultiDoLaunchAlignTest()
{
    OP_LOGI("Start to run UT MultiDoLaunchAlignTest -->");
    GetLauncherCtx().Reset();
    aclrtStream stream = 0;

    // creat OpKernelBin
    const char* p = std::getenv("ASCEND_OPP_PATH");
    EXPECT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(jsonPath, sizeof(jsonPath), sizeof(jsonPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.json",
               p);
    snprintf_s(binPath, sizeof(binPath), sizeof(binPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.o",
               p);
    uint32_t opType = op::OpTypeDict::ToOpType("QuantBatchMatmulV3");
    OpKernelBin kernelBin(opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, false, false);
    kernelBin.interCoreSync_ = false;
    kernelBin.genPlaceholder_ = false;
    kernelBin.hasDevPtrArg_ = false;
    kernelBin.isFatbin_ = true;
    kernelBin.currDevId_ = 0;
    auto f = [](void*& hdl) -> aclnnStatus {
        hdl = nullptr;
        return ACLNN_SUCCESS;
    };
    kernelBin.binHandle_[0].InitVar(f);

    // create input output workspace outputshape
    op::Shape selfShape{33, 15, 64};
    op::Shape outShape{33, 15, 64};
    op::Shape idxShape{33, 15, 64};
    op::Shape wsShape{32};

    // input
    int* ptr1 = new int;
    aclTensor tensor1(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr1);
    tensor1.SetFromWorkspace(false);
    int* ptr2 = new int;
    auto tensor2 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr2);
    int* ptr3 = new int;
    auto tensor3 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND, ptr3);
    aclTensor* tensor4 = nullptr;
    std::vector<int64_t> hostValue(10, 1);
    aclIntArray intArray(hostValue.data(), hostValue.size());
    aclTensor hostTensor(&intArray, op::DataType::DT_INT64);
    float fpValue = 3.2;
    aclScalar scalar(&fpValue, op::DataType::DT_FLOAT);

    aclTensor* input1 = &tensor1;
    aclTensor* tensor2Ptr = tensor2.release();
    tensor2Ptr->SetFromWorkspace(false);
    aclTensor* tensor3Ptr = tensor3.release();
    tensor3Ptr->SetFromWorkspace(false);

    const aclTensor* inputTensors[3] = {tensor2Ptr, tensor3Ptr, tensor4};
    aclTensorList* input2 = aclCreateTensorList(inputTensors, 3);
    aclTensor* input3 = tensor4;
    aclTensorList* input4 = nullptr;
    aclTensor* input5 = &hostTensor;
    aclTensor scalar2Tensor(&scalar, op::DataType::DT_FLOAT);
    aclTensor* input6 = &scalar2Tensor;

    // output
    aclTensor* output1 = input1;
    aclTensorList* output2 = input2;
    aclTensor* output3 = input3;
    aclTensorList* output4 = input4;

    // workspace
    int* workspacePtr = new int;
    auto tensor5 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor5Ptr = tensor5.release();
    tensor5Ptr->SetFromWorkspace(true);
    tensor5Ptr->SetWorkspaceOffset(0);
    auto tensor6 = std::make_unique<aclTensor>(selfShape, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND,
                                               workspacePtr);
    aclTensor* tensor6Ptr = tensor6.release();
    tensor6Ptr->SetFromWorkspace(true);
    tensor6Ptr->SetWorkspaceOffset(512);
    const aclTensor* workspaceTensors[2] = {tensor5Ptr, tensor6Ptr};
    aclTensorList* workspace1 = aclCreateTensorList(workspaceTensors, 2);

    // outshape
    aclTensor* outshapeTensor = input1;

    auto input = OP_INPUT(input1, input2, input3, input4, input5, input6);
    auto output = OP_OUTPUT(output1, output2, output3, output4);
    auto outshape = OP_OUTSHAPE(outshapeTensor, 0);

    auto ctx = op::MakeOpArgContext(input, output, outshape);
    ctx->AppendOpWorkspaceArg(workspace1);

    // init cache
    InitExecutorCacheThreadLocal();
    auto in = std::make_tuple(input1, input2, input3, input4, input5, input6);
    auto out = std::make_tuple(output1, output2, output3, output4, outshapeTensor);
    CalculateHashKey(in);
    CalculateHashKey(out);

    // init tiling res
    TilingCtxOutput tilingOutput{};

    op::internal::ExpandableRtsArgBuffer buffer;
    // launchArgCap=64 < 120 触发 launch arg 扩容
    // tilingHostDataCap=200: tilingData(168) 不扩容，AppendHostArg 阶段(168+80=248>200) 触发扩容
    buffer.Init(64, 200);
    int64_t* tilingDataData = static_cast<int64_t*>(buffer.GetTilingDataAddr());
    for (size_t i = 0; i < 21; i++) {
        tilingDataData[i] = i;
    }
    op::internal::TilingData* tilingData = buffer.GetTilingDataPtr();
    tilingData->data_ = buffer.GetTilingDataAddr();
    tilingData->data_size_ = sizeof(size_t) * 21;
    tilingData->capacity_ = TEST_TILING_HOST_DATA_INIT_CAP;

    uint64_t tilingKey = 10020;
    int64_t numBlocks = 16;
    uint8_t scheduleMode = 1;
    uint32_t dynUBufSize = 888;

    tilingOutput.tilingKey_ = &tilingKey;
    tilingOutput.numBlocks_ = &numBlocks;
    tilingOutput.tilingData_ = tilingData;
    tilingOutput.scheduleMode_ = &scheduleMode;
    tilingOutput.dynUBufSize_ = &dynUBufSize;
    tilingOutput.rtsArgBuffer_ = &buffer;
    buffer.RegisterOutputTilingDataPtr(&tilingOutput.tilingData_);

    // run launch
    MultiDoLaunchAlignTestAclrtStub aclrtStub;
    aclrtStub.input1 = ptr1;
    aclrtStub.input2_1 = ptr2;
    aclrtStub.input2_2 = ptr3;
    aclrtStub.input2_3 = nullptr;
    aclrtStub.input3 = nullptr;
    aclrtStub.input4 = nullptr;
    aclrtStub.output1 = ptr1;
    aclrtStub.output2_1 = ptr2;
    aclrtStub.output2_2 = ptr3;
    aclrtStub.output2_3 = nullptr;
    aclrtStub.output3 = nullptr;
    aclrtStub.output4 = nullptr;
    aclrtStub.outShape = ptr1;
    aclrtStub.workspace1 = workspacePtr;
    aclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    aclrtStub.overflow = (void*)0x005;

    AclrtStub::GetInstance()->Install(&aclrtStub);

    op::internal::GetThreadLocalContext().cacheOpInfoSwitch_ = true;
    MultiDoLaunchAlignTestDumpStub dumpStub;
    Adx::DumpStub::GetInstance()->Install(&dumpStub);

    std::vector<int32_t> tensorOffset;
    auto opExecCache = new OpExecCache();
    opExecCache->hashKey_ = 1;
    opExecCache->SetCacheBuf(GetCacheBuf());
    GetOpCacheContext().SetOpCache(opExecCache);
    auto rc = kernelBin.DoLaunch(&tilingOutput, stream, false, ctx, tensorOffset);

    for (int32_t i = 0; i < 10; i++) {
        EXPECT_EQ(tensorOffset[i], i);
    }

    const std::vector<uint64_t> tensorSizeInfo = {63360, 63360, 63360, 96,    32,   63360,
                                                  63360, 63360, 63360, 63360, 63360};
    const std::vector<uint64_t> shapeInfo = {3,  33, 15, 64, 3,  33, 15, 64, 3,  33, 15, 64, 1,  10, 1, 1,  3,  33,
                                             15, 64, 3,  33, 15, 64, 3,  33, 15, 64, 3,  33, 15, 64, 3, 33, 15, 64};
    dumpStub.CheckDFXInfoDump(tensorSizeInfo, shapeInfo);

    AclrtStub::GetInstance()->UnInstall();

    MultiDoLaunchAlignTestCacheAclrtStub cacheAclrtStub;
    cacheAclrtStub.input1 = ptr1;
    cacheAclrtStub.input2_1 = ptr2;
    cacheAclrtStub.input2_2 = ptr3;
    cacheAclrtStub.input2_3 = nullptr;
    cacheAclrtStub.input3 = nullptr;
    cacheAclrtStub.input4 = nullptr;
    cacheAclrtStub.output1 = ptr1;
    cacheAclrtStub.output2_1 = ptr2;
    cacheAclrtStub.output2_2 = ptr3;
    cacheAclrtStub.output2_3 = nullptr;
    cacheAclrtStub.output3 = nullptr;
    cacheAclrtStub.output4 = nullptr;
    cacheAclrtStub.outShape = ptr1;
    cacheAclrtStub.workspace1 = workspacePtr;
    cacheAclrtStub.workspace2 = reinterpret_cast<char*>(workspacePtr) + 512;
    cacheAclrtStub.overflow = (void*)0x005;
    AclrtStub::GetInstance()->Install(&cacheAclrtStub);

    OpExecCacheWrap* cacheWrap = CreateCacheWrap(opExecCache);
    cacheWrap->Run(workspacePtr, stream);

    AclrtStub::GetInstance()->UnInstall();
    Adx::DumpStub::GetInstance()->UnInstall();
    op::internal::GetThreadLocalContext().cacheOpInfoSwitch_ = false;

    // tear down
    delete ptr1;
    delete ptr2;
    delete ptr3;
    delete workspacePtr;
    delete opExecCache;
    delete cacheWrap;
    aclDestroyTensorList(input2);
    aclDestroyTensorList(workspace1);
}

class InvalidFunctionHandleAclrtStub : public AclrtStub {
public:
    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum)
    {
        if (returnInvalidHandleFlag == true) {
            OP_LOGI("return ACL_ERROR_RT_INVALID_HANDLE");
            returnInvalidHandleFlag = false;
            return ACL_ERROR_RT_INVALID_HANDLE;
        }
        return ACL_SUCCESS;
    }

    bool returnInvalidHandleFlag{false};
};

// fat bin: true
static void TestInvalidFunctionHandle1()
{
    OP_LOGI("Start to run UT TestInvalidFunctionHandle 1 -->");
    // init OpArgContext
    op::Shape selfShape{10};
    op::Shape outShape{10};

    aclOpExecutor exe;
    int64_t inputData[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto self = exe.AllocIntArray(inputData, 10);
    auto inputTensor = exe.ConvertToTensor(self, op::DataType::DT_INT64);
    auto outputTensor = exe.AllocTensor(outShape, op::DataType::DT_INT32);

    auto input_arg = OP_INPUT(inputTensor);
    auto output_arg = OP_OUTPUT(outputTensor);
    auto ctx = op::MakeOpArgContext(input_arg, output_arg);

    // init op kernel bin
    bool genPlaceholder = false, hasDevPtrArg = false;
    auto kernelBin = CreateFakeOpKernelBin(genPlaceholder, hasDevPtrArg);
    kernelBin->interCoreSync_ = false;
    kernelBin->isFatbin_ = true;
    kernelBin->currDevId_ = 0;
    auto f = [](void*& hdl) -> aclnnStatus {
        hdl = (void*)0x11223344;
        return ACLNN_SUCCESS;
    };
    kernelBin->binHandle_[0].InitVar(f);

    // init tiling data
    op::internal::ExpandableRtsArgBuffer buffer;
    buffer.Init(TEST_LAUNCH_ARG_INIT_CAP, TEST_TILING_HOST_DATA_INIT_CAP);
    int64_t* tilingDataData = static_cast<int64_t*>(buffer.GetTilingDataAddr());
    for (size_t i = 0; i < 21; i++) {
        tilingDataData[i] = i;
    }
    op::internal::TilingData* tilingData = buffer.GetTilingDataPtr();
    tilingData->data_ = buffer.GetTilingDataAddr();
    tilingData->data_size_ = sizeof(size_t) * 21;
    tilingData->capacity_ = TEST_TILING_HOST_DATA_INIT_CAP;

    uint64_t tilingKey = 10020;
    int64_t numBlocks = 16;
    uint8_t scheduleMode = 1;
    uint32_t dynUBufSize = 888;

    TilingCtxOutput tilingOutput;
    tilingOutput.tilingKey_ = &tilingKey;
    tilingOutput.numBlocks_ = &numBlocks;
    tilingOutput.tilingData_ = tilingData;
    tilingOutput.scheduleMode_ = &scheduleMode;
    tilingOutput.dynUBufSize_ = &dynUBufSize;
    tilingOutput.rtsArgBuffer_ = &buffer;
    buffer.RegisterOutputTilingDataPtr(&tilingOutput.tilingData_);

    InvalidFunctionHandleAclrtStub aclrtStub;
    aclrtStub.returnInvalidHandleFlag = true;
    AclrtStub::GetInstance()->Install(&aclrtStub);
    std::vector<int32_t> tensorOffset;
    auto opExecCache = new OpExecCache();
    opExecCache->hashKey_ = 1;
    opExecCache->SetCacheBuf(GetCacheBuf());
    GetOpCacheContext().SetOpCache(opExecCache);
    aclrtStream stream = 0;
    auto rc = kernelBin->DoLaunch(&tilingOutput, stream, false, ctx, tensorOffset);
    EXPECT_EQ(rc, ACLNN_SUCCESS);

    opExecCache->Finalize();
    opExecCache->SetUse();

    void* globalCacheBuf = GetCacheBuf();
    int64_t* bufPtr = static_cast<int64_t*>(globalCacheBuf);
    for (size_t i = 0; i < 200; i++) {
        bufPtr[i] = i;
    }

    aclrtStub.returnInvalidHandleFlag = true;
    OpExecCacheWrap* cacheWrap = CreateCacheWrap(opExecCache);
    rc = cacheWrap->Run(nullptr, stream);
    EXPECT_EQ(rc, ACLNN_SUCCESS);
    AclrtStub::GetInstance()->UnInstall();

    delete opExecCache;
    delete cacheWrap;
}

// fat bin: false
static void TestInvalidFunctionHandle2()
{
    OP_LOGI("Start to run UT TestInvalidFunctionHandle 2 -->");
    // init OpArgContext
    op::Shape workspaceShape{10};

    int workspace[10] = {0};
    int* workspacePtr = workspace;
    aclTensor wsTensor(workspaceShape, op::DataType::DT_INT32, op::Format::FORMAT_ND, workspacePtr);
    wsTensor.SetFromWorkspace(true);
    wsTensor.SetWorkspaceOffset(0);
    aclTensor* wsTensorPtr = &wsTensor;

    auto workspace_arg = OP_WORKSPACE(wsTensorPtr);
    auto ctx = op::MakeOpArgContext(workspace_arg);

    // creat OpKernelBin
    const char* p = std::getenv("ASCEND_OPP_PATH");
    EXPECT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(jsonPath, sizeof(jsonPath), sizeof(jsonPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/mem_set/"
               "MemSet_1a6864193b99ef93ef38616f04a712ab_high_performance.json",
               p);
    snprintf_s(binPath, sizeof(binPath), sizeof(binPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/mem_set/"
               "MemSet_1a6864193b99ef93ef38616f04a712ab_high_performance.o.o",
               p);
    uint32_t opType = op::OpTypeDict::ToOpType("Memset");
    OpKernelBin kernelBin(opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, false, false);

    kernelBin.interCoreSync_ = false;
    kernelBin.isFatbin_ = false;
    kernelBin.currDevId_ = 0;
    auto f = [](void*& hdl) -> aclnnStatus {
        hdl = (void*)0x11223344;
        return ACLNN_SUCCESS;
    };
    kernelBin.binHandle_[0].InitVar(f);

    // init tiling data
    op::internal::ExpandableRtsArgBuffer buffer;
    buffer.Init(TEST_LAUNCH_ARG_INIT_CAP, TEST_TILING_HOST_DATA_INIT_CAP);
    int64_t* tilingDataData = static_cast<int64_t*>(buffer.GetTilingDataAddr());
    for (size_t i = 0; i < 21; i++) {
        tilingDataData[i] = i;
    }
    op::internal::TilingData* tilingData = buffer.GetTilingDataPtr();
    tilingData->data_ = buffer.GetTilingDataAddr();
    tilingData->data_size_ = sizeof(size_t) * 21;
    tilingData->capacity_ = TEST_TILING_HOST_DATA_INIT_CAP;

    uint64_t tilingKey = 10020;
    int64_t numBlocks = 16;
    uint8_t scheduleMode = 1;
    uint32_t dynUBufSize = 888;

    TilingCtxOutput tilingOutput;
    tilingOutput.tilingKey_ = &tilingKey;
    tilingOutput.numBlocks_ = &numBlocks;
    tilingOutput.tilingData_ = tilingData;
    tilingOutput.scheduleMode_ = &scheduleMode;
    tilingOutput.dynUBufSize_ = &dynUBufSize;
    tilingOutput.rtsArgBuffer_ = &buffer;
    buffer.RegisterOutputTilingDataPtr(&tilingOutput.tilingData_);

    InvalidFunctionHandleAclrtStub aclrtStub;
    aclrtStub.returnInvalidHandleFlag = true;
    AclrtStub::GetInstance()->Install(&aclrtStub);
    std::vector<int32_t> tensorOffset;
    auto opExecCache = new OpExecCache();
    opExecCache->hashKey_ = 1;
    opExecCache->SetCacheBuf(GetCacheBuf());
    GetOpCacheContext().SetOpCache(opExecCache);
    aclrtStream stream = 0;
    aclnnStatus rc = kernelBin.JsonLoad();
    EXPECT_EQ(rc, ACLNN_SUCCESS);
    rc = kernelBin.DoLaunch(&tilingOutput, stream, false, ctx, tensorOffset);
    EXPECT_EQ(rc, ACLNN_SUCCESS);

    opExecCache->Finalize();
    opExecCache->SetUse();

    void* globalCacheBuf = GetCacheBuf();
    int64_t* bufPtr = static_cast<int64_t*>(globalCacheBuf);
    for (size_t i = 0; i < 200; i++) {
        bufPtr[i] = i;
    }

    aclrtStub.returnInvalidHandleFlag = true;
    OpExecCacheWrap* cacheWrap = CreateCacheWrap(opExecCache);
    rc = cacheWrap->Run(nullptr, stream);
    EXPECT_EQ(rc, ACLNN_SUCCESS);
    AclrtStub::GetInstance()->UnInstall();

    delete opExecCache;
    delete cacheWrap;
}

TEST_F(OpKernelMultiThreadUT, SingleDoLaunchTest)
{
    vector<Functional> funVec = {MultiDoLaunchAlignTest,   MultiDoLaunchNormalTest2,   MultiDoLaunchNormalTest3,
                                 MultiDoLaunchNormalTest4, TestInvalidFunctionHandle1, TestInvalidFunctionHandle2};
    for (int i = 0; i < funVec.size(); i++) {
        funVec[i]();
    }
}

TEST_F(OpKernelMultiThreadUT, MultiDoLaunchTest)
{
    vector<Functional> funVec = {MultiDoLaunchAlignTest,   MultiDoLaunchNormalTest2,   MultiDoLaunchNormalTest3,
                                 MultiDoLaunchNormalTest4, TestInvalidFunctionHandle1, TestInvalidFunctionHandle2};

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> distrib(0, funVec.size() - 1);
    const uint64_t threadCount = funVec.size() * 180;
    vector<std::thread> threadVec;
    for (int i = 0; i < threadCount; i++) {
        threadVec.emplace_back(std::thread(funVec[distrib(gen)]));
    }
    for (int i = 0; i < threadCount; i++) {
        threadVec[i].join();
    }
}

OP_TYPE_REGISTER(TestStatic);

extern "C" aclnnStatus aclnnReselectStaticKernel();
extern "C" aclnnStatus aclnnReselectStaticKernelWithPath(const char* staticKernelPath);

static void TestReselectStaticKernelFunc(pthread_barrier_t* barrier, pthread_barrier_t* barrier2)
{
    uint32_t testStaticAddOpType = op::OpTypeDict::ToOpType("TestStaticAdd");
    uint32_t conv2DOpType = op::OpTypeDict::ToOpType("Conv2D");
    uint32_t testStaticOpType = op::OpTypeDict::ToOpType("TestStatic");
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticAddOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(conv2DOpType);

    auto& testStaticAddKernel = op::internal::KernelMgr::getInstance().kernel_[testStaticAddOpType];
    size_t numOfTSADynKernels = testStaticAddKernel.bins_.size();
    EXPECT_EQ(numOfTSADynKernels > 0, true);
    EXPECT_EQ(testStaticAddKernel.staticBins_.size(), 1);

    auto& conv2DKernel = op::internal::KernelMgr::getInstance().kernel_[conv2DOpType];
    size_t numOfConv2DDynKernels = conv2DKernel.bins_.size();
    EXPECT_EQ(numOfConv2DDynKernels > 0, true);
    EXPECT_EQ(conv2DKernel.staticBins_.size(), 2); // There is debug static kernel here

    auto& testStaticKernel = op::internal::KernelMgr::getInstance().kernel_[testStaticOpType];
    EXPECT_EQ(testStaticKernel.bins_.size(), 0);
    EXPECT_EQ(testStaticKernel.staticBins_.size(), 0);

    const char* api1 = "AclnnTestStaticAdd";
    op::internal::GetThreadLocalContext().usePTAHash_ = true;
    op::internal::GetThreadLocalContext().cacheApi_ = api1;

    op::internal::GetThreadLocalContext().hashKey_ = 111;
    op::internal::GetThreadLocalContext().cacheHashKey_ = nullptr;
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 0;
    OpExecCache* cache1 = new OpExecCache();
    cache1->SetUse();
    EXPECT_EQ(AddOpExecCache(cache1), true);
    EXPECT_EQ(GetOpExecCache(111), cache1);

    op::internal::GetThreadLocalContext().hashKey_ = 222;
    op::internal::GetThreadLocalContext().cacheHashKey_ = nullptr;
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 0;
    OpExecCache* cache2 = new OpExecCache();
    cache2->SetUse();
    EXPECT_EQ(AddOpExecCache(cache2), true);
    EXPECT_EQ(GetOpExecCache(222), cache2);
    uint64_t workspaceSize = 0;
    aclOpExecutor* exec = PTAGetExecCache(222, &workspaceSize);
    uint64_t* magicNum = reinterpret_cast<uint64_t*>(exec);
    EXPECT_EQ(*magicNum, op::internal::K_CACHE_WRAP_MAGIC_NUMBER);
    op::internal::OpExecCacheWrap* cacheWrap = reinterpret_cast<op::internal::OpExecCacheWrap*>(exec);
    EXPECT_EQ(cacheWrap->opExecCache_, cache2);
    delete cacheWrap;

    op::internal::GetThreadLocalContext().hashKey_ = 0;
    op::internal::GetThreadLocalContext().cacheHashKey_ = (uint8_t*)"hello111";
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 8;
    OpExecCache* cache21 = new OpExecCache();
    cache21->SetUse();
    EXPECT_EQ(AddOpExecCache(cache21), true);
    OpCacheKey key21;
    key21.buf = op::internal::GetThreadLocalContext().cacheHashKey_;
    key21.len = op::internal::GetThreadLocalContext().cacheHashKeyLen_;
    EXPECT_EQ(GetOpExecCache(key21), cache21);

    op::internal::GetThreadLocalContext().hashKey_ = 0;
    op::internal::GetThreadLocalContext().cacheHashKey_ = (uint8_t*)"hello222";
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 8;
    OpExecCache* cache22 = new OpExecCache();
    cache22->SetUse();
    EXPECT_EQ(AddOpExecCache(cache22), true);
    OpCacheKey key22;
    key22.buf = op::internal::GetThreadLocalContext().cacheHashKey_;
    key22.len = op::internal::GetThreadLocalContext().cacheHashKeyLen_;
    EXPECT_EQ(GetOpExecCache(key22), cache22);
    uint64_t workspaceSize2 = 0;
    aclOpExecutor* exec2 = PTAFindExecCache((uint8_t*)"hello222", 8, &workspaceSize2);
    uint64_t* magicNum2 = reinterpret_cast<uint64_t*>(exec2);
    EXPECT_EQ(*magicNum2, op::internal::K_CACHE_WRAP_MAGIC_NUMBER);
    op::internal::OpExecCacheWrap* cacheWrap2 = reinterpret_cast<op::internal::OpExecCacheWrap*>(exec2);
    EXPECT_EQ(cacheWrap2->opExecCache_, cache22);
    delete cacheWrap2;

    // 在这里等待所有线程到达屏障
    pthread_barrier_wait(barrier);
    aclnnReselectStaticKernel();

    EXPECT_EQ(GetOpExecCache(111), nullptr);
    EXPECT_EQ(GetOpExecCache(222), nullptr);
    EXPECT_EQ(GetOpExecCache(key21), nullptr);
    EXPECT_EQ(GetOpExecCache(key22), nullptr);

    EXPECT_EQ(testStaticAddKernel.bins_.size(), numOfTSADynKernels);
    EXPECT_EQ(testStaticAddKernel.staticBins_.size(), 1); // reselect 不清空 staticBins_, AppendStaticBin 按 binPath
                                                          // 去重, 重新 init 时相同 binPath 不重复加载, size 不变
    EXPECT_EQ(conv2DKernel.bins_.size(), numOfConv2DDynKernels);
    EXPECT_EQ(conv2DKernel.staticBins_.size(),
              2); // reselect 不清空 staticBins_, enableDebug 仍开, 含 1 static + 1 debug

    pthread_barrier_wait(barrier2);
    OP_LOGI("pthread_barrier_wait2");
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticAddOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(conv2DOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticOpType);

    EXPECT_EQ(testStaticAddKernel.bins_.size(), numOfTSADynKernels);
    EXPECT_EQ(testStaticAddKernel.staticBins_.size(), 1);
    EXPECT_EQ(conv2DKernel.bins_.size(), numOfConv2DDynKernels);
    EXPECT_EQ(conv2DKernel.staticBins_.size(),
              2); // reselect 不清空 staticBins_, enableDebug 仍开, AppendStaticBin 按 binPath 去重, size 不变
    EXPECT_EQ(testStaticKernel.bins_.size() > 0, true);
    EXPECT_EQ(testStaticKernel.staticBins_.size() > 0, true);

    // 再次add缓存，测试缓存的添加与opcacheManager的析构能力是否正常
    op::internal::GetThreadLocalContext().hashKey_ = 333;
    op::internal::GetThreadLocalContext().cacheHashKey_ = nullptr;
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 0;
    OpExecCache* cache3 = new OpExecCache();
    cache3->SetUse();
    EXPECT_EQ(AddOpExecCache(cache3), true);
    EXPECT_EQ(GetOpExecCache(333), cache3);

    op::internal::GetThreadLocalContext().hashKey_ = 0;
    op::internal::GetThreadLocalContext().cacheHashKey_ = (uint8_t*)"hello333";
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 8;
    OpExecCache* cache23 = new OpExecCache();
    cache23->SetUse();
    EXPECT_EQ(AddOpExecCache(cache23), true);
    OpCacheKey key23;
    key23.buf = op::internal::GetThreadLocalContext().cacheHashKey_;
    key23.len = op::internal::GetThreadLocalContext().cacheHashKeyLen_;
    EXPECT_EQ(GetOpExecCache(key23), cache23);
}

// 镜像 TestReselectStaticKernelFunc，唯一区别：调用 aclnnReselectStaticKernelWithPath(getenv("ASCEND_OPP_PATH"))
// 替代无参版本 aclnnReselectStaticKernel()，验证 reload 流程在传入合法 OPP 路径时与无参版本行为对称
static void TestReselectStaticKernelWithPathFunc(pthread_barrier_t* barrier, pthread_barrier_t* barrier2)
{
    uint32_t testStaticAddOpType = op::OpTypeDict::ToOpType("TestStaticAdd");
    uint32_t conv2DOpType = op::OpTypeDict::ToOpType("Conv2D");
    uint32_t testStaticOpType = op::OpTypeDict::ToOpType("TestStatic");
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticAddOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(conv2DOpType);

    auto& testStaticAddKernel = op::internal::KernelMgr::getInstance().kernel_[testStaticAddOpType];
    size_t numOfTSADynKernels = testStaticAddKernel.bins_.size();
    EXPECT_EQ(numOfTSADynKernels > 0, true);
    EXPECT_EQ(testStaticAddKernel.staticBins_.size(), 1);

    auto& conv2DKernel = op::internal::KernelMgr::getInstance().kernel_[conv2DOpType];
    size_t numOfConv2DDynKernels = conv2DKernel.bins_.size();
    EXPECT_EQ(numOfConv2DDynKernels > 0, true);
    EXPECT_EQ(conv2DKernel.staticBins_.size(), 2); // There is debug static kernel here

    auto& testStaticKernel = op::internal::KernelMgr::getInstance().kernel_[testStaticOpType];
    // 不验证 testStatic 初始状态 —— TestReselectStaticKernel 已对此覆盖；
    // 两个测试共享 KernelMgr 单例，此处 testStatic 可能已被加载（bins_/staticBins_ 非 0）；
    // 本测试核心目标是验证 reselect + withPath 行为对称

    const char* api1 = "AclnnTestStaticAdd";
    op::internal::GetThreadLocalContext().usePTAHash_ = true;
    op::internal::GetThreadLocalContext().cacheApi_ = api1;

    op::internal::GetThreadLocalContext().hashKey_ = 111;
    op::internal::GetThreadLocalContext().cacheHashKey_ = nullptr;
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 0;
    OpExecCache* cache1 = new OpExecCache();
    cache1->SetUse();
    EXPECT_EQ(AddOpExecCache(cache1), true);
    EXPECT_EQ(GetOpExecCache(111), cache1);

    op::internal::GetThreadLocalContext().hashKey_ = 222;
    op::internal::GetThreadLocalContext().cacheHashKey_ = nullptr;
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 0;
    OpExecCache* cache2 = new OpExecCache();
    cache2->SetUse();
    EXPECT_EQ(AddOpExecCache(cache2), true);
    EXPECT_EQ(GetOpExecCache(222), cache2);
    uint64_t workspaceSize = 0;
    aclOpExecutor* exec = PTAGetExecCache(222, &workspaceSize);
    uint64_t* magicNum = reinterpret_cast<uint64_t*>(exec);
    EXPECT_EQ(*magicNum, op::internal::K_CACHE_WRAP_MAGIC_NUMBER);
    op::internal::OpExecCacheWrap* cacheWrap = reinterpret_cast<op::internal::OpExecCacheWrap*>(exec);
    EXPECT_EQ(cacheWrap->opExecCache_, cache2);
    delete cacheWrap;

    op::internal::GetThreadLocalContext().hashKey_ = 0;
    op::internal::GetThreadLocalContext().cacheHashKey_ = (uint8_t*)"hello111";
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 8;
    OpExecCache* cache21 = new OpExecCache();
    cache21->SetUse();
    EXPECT_EQ(AddOpExecCache(cache21), true);
    OpCacheKey key21;
    key21.buf = op::internal::GetThreadLocalContext().cacheHashKey_;
    key21.len = op::internal::GetThreadLocalContext().cacheHashKeyLen_;
    EXPECT_EQ(GetOpExecCache(key21), cache21);

    op::internal::GetThreadLocalContext().hashKey_ = 0;
    op::internal::GetThreadLocalContext().cacheHashKey_ = (uint8_t*)"hello222";
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 8;
    OpExecCache* cache22 = new OpExecCache();
    cache22->SetUse();
    EXPECT_EQ(AddOpExecCache(cache22), true);
    OpCacheKey key22;
    key22.buf = op::internal::GetThreadLocalContext().cacheHashKey_;
    key22.len = op::internal::GetThreadLocalContext().cacheHashKeyLen_;
    EXPECT_EQ(GetOpExecCache(key22), cache22);
    uint64_t workspaceSize2 = 0;
    aclOpExecutor* exec2 = PTAFindExecCache((uint8_t*)"hello222", 8, &workspaceSize2);
    uint64_t* magicNum2 = reinterpret_cast<uint64_t*>(exec2);
    EXPECT_EQ(*magicNum2, op::internal::K_CACHE_WRAP_MAGIC_NUMBER);
    op::internal::OpExecCacheWrap* cacheWrap2 = reinterpret_cast<op::internal::OpExecCacheWrap*>(exec2);
    EXPECT_EQ(cacheWrap2->opExecCache_, cache22);
    delete cacheWrap2;

    // 在这里等待所有线程到达屏障
    pthread_barrier_wait(barrier);
    // 与 TestReselectStaticKernelFunc 的唯一区别：调用 withPath 版本，传入环境变量 ASCEND_OPP_PATH
    // 多线程函数中禁用 ASSERT_*，用 if-return 模式处理 nullptr
    const char* oppPath = std::getenv("ASCEND_OPP_PATH");
    if (oppPath == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER, "ASCEND_OPP_PATH not set");
        return;
    }
    aclnnReselectStaticKernelWithPath(oppPath);

    EXPECT_EQ(GetOpExecCache(111), nullptr);
    EXPECT_EQ(GetOpExecCache(222), nullptr);
    EXPECT_EQ(GetOpExecCache(key21), nullptr);
    EXPECT_EQ(GetOpExecCache(key22), nullptr);

    EXPECT_EQ(testStaticAddKernel.bins_.size(), numOfTSADynKernels);
    EXPECT_EQ(testStaticAddKernel.staticBins_.size(), 1); // reselect 不清空 staticBins_, AppendStaticBin 按 binPath
                                                          // 去重, 重新 init 时相同 binPath 不重复加载, size 不变
    EXPECT_EQ(conv2DKernel.bins_.size(), numOfConv2DDynKernels);
    EXPECT_EQ(conv2DKernel.staticBins_.size(),
              2); // reselect 不清空 staticBins_, enableDebug 仍开, 含 1 static + 1 debug

    pthread_barrier_wait(barrier2);
    OP_LOGI("pthread_barrier_wait2");
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticAddOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(conv2DOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticOpType);

    EXPECT_EQ(testStaticAddKernel.bins_.size(), numOfTSADynKernels);
    EXPECT_EQ(testStaticAddKernel.staticBins_.size(), 1);
    EXPECT_EQ(conv2DKernel.bins_.size(), numOfConv2DDynKernels);
    EXPECT_EQ(conv2DKernel.staticBins_.size(),
              2); // reselect 不清空 staticBins_, enableDebug 仍开, AppendStaticBin 按 binPath 去重, size 不变
    EXPECT_EQ(testStaticKernel.bins_.size() > 0, true);
    EXPECT_EQ(testStaticKernel.staticBins_.size() > 0, true);

    // 再次add缓存，测试缓存的添加与opcacheManager的析构能力是否正常
    op::internal::GetThreadLocalContext().hashKey_ = 333;
    op::internal::GetThreadLocalContext().cacheHashKey_ = nullptr;
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 0;
    OpExecCache* cache3 = new OpExecCache();
    cache3->SetUse();
    EXPECT_EQ(AddOpExecCache(cache3), true);
    EXPECT_EQ(GetOpExecCache(333), cache3);

    op::internal::GetThreadLocalContext().hashKey_ = 0;
    op::internal::GetThreadLocalContext().cacheHashKey_ = (uint8_t*)"hello333";
    op::internal::GetThreadLocalContext().cacheHashKeyLen_ = 8;
    OpExecCache* cache23 = new OpExecCache();
    cache23->SetUse();
    EXPECT_EQ(AddOpExecCache(cache23), true);
    OpCacheKey key23;
    key23.buf = op::internal::GetThreadLocalContext().cacheHashKey_;
    key23.len = op::internal::GetThreadLocalContext().cacheHashKeyLen_;
    EXPECT_EQ(GetOpExecCache(key23), cache23);
}

TEST_F(OpKernelMultiThreadUT, TestReselectStaticKernel)
{
    op::GenOpTypeId("TestStatic");
    op::GenOpTypeId("TestStaticAdd");
    op::GenOpTypeId("Conv2D");
    // 启用 debug kernel，使 Conv2D 能同时加载 static 与 debug static 二进制（满足 line 1988 的初始期望）
    op::internal::systemConfig.SetEnableDebugKernelFlag(true);
    ScopedEnvironmentVariable cacheLimit("ACLNN_CACHE_LIMIT");
    setenv("ACLNN_CACHE_LIMIT", "10000", 1);

    // 单线程预初始化被测 op，避免多线程首次 init 时 mock 环境下 dynamic kernel 加载竞态/失败
    // 注意：故意不预 init testStaticOpType —— 原测试设计要求 testStatic 在初始加载阶段不加载
    // （line 1992 期望 staticBins_ == 0），仅在 reselect 后的 line 2068 首次 init 才加载
    uint32_t testStaticAddOpType = op::OpTypeDict::ToOpType("TestStaticAdd");
    uint32_t conv2DOpType = op::OpTypeDict::ToOpType("Conv2D");
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticAddOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(conv2DOpType);

    constexpr uint32_t LAUNCH_THREADS = 20;
    pthread_barrier_t barrier;
    auto ret = pthread_barrier_init(&barrier, nullptr, LAUNCH_THREADS); // 初始化屏障，指定需要等待的线程数
    if (ret != 0) {
        OP_LOGW("pthread_barrier_init failed (Error: %s)", strerror(ret));
    }

    pthread_barrier_t barrier2;
    ret = pthread_barrier_init(&barrier2, nullptr, LAUNCH_THREADS);

    vector<std::thread> threadVec;
    for (uint32_t i = 0; i < LAUNCH_THREADS; i++) {
        threadVec.emplace_back(std::thread(TestReselectStaticKernelFunc, &barrier, &barrier2));
    }
    for (auto& t : threadVec) {
        t.join();
    }
    ret = pthread_barrier_destroy(&barrier);
    ret = pthread_barrier_destroy(&barrier2);
    // 还原 debug kernel flag，避免污染同 fixture 其他测试
    op::internal::systemConfig.SetEnableDebugKernelFlag(false);
}

// 镜像 TestReselectStaticKernel，唯一区别：线程函数从 TestReselectStaticKernelFunc 改为
// TestReselectStaticKernelWithPathFunc（调用 withPath 版本 reload）。fixture 适配（注册 op type、
// 启用 debug、预 init testStaticAdd 和 Conv2D、LAUNCH_THREADS=20、结束前 restore enableDebug）完全对称
TEST_F(OpKernelMultiThreadUT, TestReselectStaticKernelWithPath)
{
    op::GenOpTypeId("TestStatic");
    op::GenOpTypeId("TestStaticAdd");
    op::GenOpTypeId("Conv2D");
    // 启用 debug kernel，使 Conv2D 能同时加载 static 与 debug static 二进制（与 TestReselectStaticKernel 对称）
    op::internal::systemConfig.SetEnableDebugKernelFlag(true);
    ScopedEnvironmentVariable cacheLimit("ACLNN_CACHE_LIMIT");
    setenv("ACLNN_CACHE_LIMIT", "10000", 1);

    // 单线程预初始化被测 op，避免多线程首次 init 时 mock 环境下 dynamic kernel 加载竞态/失败
    // 注意：故意不预 init testStaticOpType —— 原测试设计要求 testStatic 在初始加载阶段不加载
    uint32_t testStaticAddOpType = op::OpTypeDict::ToOpType("TestStaticAdd");
    uint32_t conv2DOpType = op::OpTypeDict::ToOpType("Conv2D");
    op::internal::KernelMgr::getInstance().AclOpKernelInit(testStaticAddOpType);
    op::internal::KernelMgr::getInstance().AclOpKernelInit(conv2DOpType);

    constexpr uint32_t LAUNCH_THREADS = 20;
    pthread_barrier_t barrier;
    auto ret = pthread_barrier_init(&barrier, nullptr, LAUNCH_THREADS);
    if (ret != 0) {
        OP_LOGW("pthread_barrier_init failed (Error: %s)", strerror(ret));
    }

    pthread_barrier_t barrier2;
    ret = pthread_barrier_init(&barrier2, nullptr, LAUNCH_THREADS);

    vector<std::thread> threadVec;
    for (uint32_t i = 0; i < LAUNCH_THREADS; i++) {
        threadVec.emplace_back(std::thread(TestReselectStaticKernelWithPathFunc, &barrier, &barrier2));
    }
    for (auto& t : threadVec) {
        t.join();
    }
    ret = pthread_barrier_destroy(&barrier);
    ret = pthread_barrier_destroy(&barrier2);
    // 还原 debug kernel flag，避免污染同 fixture 其他测试
    op::internal::systemConfig.SetEnableDebugKernelFlag(false);
}

extern inline uint32_t AxpyOpTypeId();

// 回归 issue#810：不同 ThreadCoreNum 的线程并发调用同一 OpKernelBin 时，
// InitTilingParseCtx 的 once 回调插入 holder 与 holder 查询必须用同一把锁保护，
// 否则 map 插入/查询/rehash 数据竞争会导致 TilingParseCtxHolder 为空或损坏。
TEST_F(OpKernelMultiThreadUT, ConcurrentInitTilingParseCtxWithDifferentCoreNum)
{
    AxpyOpTypeId();
    uint32_t opType = op::OpTypeDict::ToOpType("Axpy");
    const char* p = std::getenv("ASCEND_OPP_PATH");
    ASSERT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(jsonPath, sizeof(jsonPath), sizeof(jsonPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.json",
               p);
    snprintf_s(binPath, sizeof(binPath), sizeof(binPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.o",
               p);
    OpKernelBin kernelBin(opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, false, false);

    // 建立独立的 OpImpl 注册空间（stub 中 Axpy 已注册 tiling/tiling_parse），避免依赖其他用例先初始化
    auto& registryInstance = gert::DefaultOpImplSpaceRegistryV2::GetInstance();
    auto previousSpaceRegistry = registryInstance.GetSpaceRegistry();
    registryInstance.SetSpaceRegistry(std::make_shared<gert::OpImplSpaceRegistryV2>());
    OpRunContextMgr::InitOpFunctions(opType);
    // InitOpFunctions 的 call_once 可能已在 registry 为空的其他用例中执行过，这里强制填入，结束时恢复
    auto previousTilingFuncs = OpRunContextMgr::opTilingFuncs_[opType];
    OpRunContextMgr::opTilingFuncs_[opType] = registryInstance.GetSpaceRegistry()->GetOpImpl("Axpy");
    ASSERT_NE(OpRunContextMgr::opTilingFuncs_[opType], nullptr);

    constexpr uint32_t THREAD_NUM = 16;
    constexpr uint32_t ROUND_NUM = 64;
    constexpr uint32_t AIC_NUM = 32;
    constexpr uint32_t AIV_NUM = 56;
    pthread_barrier_t barrier;
    ASSERT_EQ(pthread_barrier_init(&barrier, nullptr, THREAD_NUM), 0);
    std::atomic<uint32_t> failCount{0};
    vector<std::thread> threadVec;
    for (uint32_t i = 0; i < THREAD_NUM; i++) {
        threadVec.emplace_back([&, i]() {
            for (uint32_t r = 0; r < ROUND_NUM; r++) {
                uint32_t idx = (r * THREAD_NUM + i) % (AIC_NUM * AIV_NUM);
                GetThreadLocalContext().opConfigInfo_.aicNum_ = idx / AIV_NUM + 1;
                GetThreadLocalContext().opConfigInfo_.aivNum_ = idx % AIV_NUM + 1;
                // 对齐线程，放大不同 key 并发插入与查询的竞争窗口
                pthread_barrier_wait(&barrier);
                if (kernelBin.InitTilingParseCtx() != ACLNN_SUCCESS) {
                    failCount++;
                    continue;
                }
                if (kernelBin.GetTilingParseCtxHolder() == nullptr) {
                    failCount++;
                }
                pthread_barrier_wait(&barrier);
            }
        });
    }
    for (auto& t : threadVec) {
        t.join();
    }
    pthread_barrier_destroy(&barrier);
    // 恢复共享的 tiling funcs 表与注册空间，避免影响同 opType 的其他用例
    OpRunContextMgr::opTilingFuncs_[opType] = previousTilingFuncs;
    if (previousSpaceRegistry == nullptr) {
        registryInstance.ClearSpaceRegistry();
    } else {
        registryInstance.SetSpaceRegistry(previousSpaceRegistry);
    }
    EXPECT_EQ(failCount.load(), 0U);
}

// 回归 issue#810 评审补充路径：once 回调中 BuildTilingParseCtx 失败后，call_once 仍把 key 标记为完成，
// 后续同 key 不再重建。读取侧必须查到空（由下游 Tiling 明确报错），且不得因 operator[] 默认插入空 holder。
TEST_F(OpKernelMultiThreadUT, InitTilingParseCtxFailureDoesNotInsertNullHolder)
{
    AxpyOpTypeId();
    uint32_t opType = op::OpTypeDict::ToOpType("Axpy");
    const char* p = std::getenv("ASCEND_OPP_PATH");
    ASSERT_NE(p, nullptr);
    KeyAndDetail key;
    key.key = "hahaha";
    size_t hashKey = 123;
    char jsonPath[1024];
    char binPath[1024];
    snprintf_s(jsonPath, sizeof(jsonPath), sizeof(jsonPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.json",
               p);
    snprintf_s(binPath, sizeof(binPath), sizeof(binPath),
               "%s/built-in/op_impl/ai_core/tbe/kernel/ascend910/axpy/"
               "Axpy_233851a3505389e43928a8bba133a74d_high_performance.o",
               p);
    OpKernelBin kernelBin(opType, jsonPath, jsonPath, binPath, key, hashKey, BinType::DYNAMIC_BIN, false, false);

    auto& registryInstance = gert::DefaultOpImplSpaceRegistryV2::GetInstance();
    auto previousSpaceRegistry = registryInstance.GetSpaceRegistry();
    registryInstance.SetSpaceRegistry(std::make_shared<gert::OpImplSpaceRegistryV2>());
    auto validTilingFuncs = registryInstance.GetSpaceRegistry()->GetOpImpl("Axpy");
    ASSERT_NE(validTilingFuncs, nullptr);
    // 先完成 InitOpFunctions 的全局 once，再强制置空 tiling funcs，保证首次构建必失败
    OpRunContextMgr::InitOpFunctions(opType);
    auto previousTilingFuncs = OpRunContextMgr::opTilingFuncs_[opType];
    OpRunContextMgr::opTilingFuncs_[opType] = nullptr;
    EXPECT_NE(kernelBin.InitTilingParseCtx(), ACLNN_SUCCESS);
    EXPECT_EQ(kernelBin.GetTilingParseCtxHolder(), nullptr);
    // 恢复有效 tiling funcs 后再次调用：once 已完成不会重建，读取仍须为空，且 map 不得残留默认插入的空 holder
    OpRunContextMgr::opTilingFuncs_[opType] = validTilingFuncs;
    (void)kernelBin.InitTilingParseCtx();
    EXPECT_EQ(kernelBin.GetTilingParseCtxHolder(), nullptr);
    ThreadCoreNum coreKey(GetThreadLocalContext().opConfigInfo_.aicNum_, GetThreadLocalContext().opConfigInfo_.aivNum_);
    EXPECT_EQ(kernelBin.tilingParseCtxHolder_.find(coreKey), kernelBin.tilingParseCtxHolder_.end());

    OpRunContextMgr::opTilingFuncs_[opType] = previousTilingFuncs;
    if (previousSpaceRegistry == nullptr) {
        registryInstance.ClearSpaceRegistry();
    } else {
        registryInstance.SetSpaceRegistry(previousSpaceRegistry);
    }
}

// ==================== funcHandleWithTilingKey_ 的并发读写 ====================
// OpKernelBin 被进程内所有下发线程共享。InitFunctionHandle 持 funcHandleMutex_ 向 funcHandleWithTilingKey_
// 插入新的 tilingKey（插入可能触发扩容），而取函数句柄的几处都不持这把锁：DoLaunch 取句柄处、
// DoLaunchKernel 失败恢复路径中重新初始化后的取句柄处。一边插入、一边取用属于 unordered_map 的数据竞争：
// 取用方可能遍历到扩容中途的桶，取到其他 tilingKey 的句柄，或访问已释放的旧桶数组而崩溃。
// 以下用例让"取用已存在 tilingKey 的下发"与"首次使用新 tilingKey 的下发"并发执行，核对每次下发
// 取到的句柄是否属于本次的 tilingKey。
namespace {
// 句柄由 tilingKey 换算得到，下发时据此核对取到的句柄是否属于本次的 tilingKey；加基数是为了避开空句柄
constexpr uint64_t FUNC_HANDLE_KEY_BASE = 0x1000ULL;
// 压测线程未在时限内结束视为失败：表结构被破坏后，查找可能陷入死循环
constexpr uint32_t STRESS_THREAD_TIMEOUT_SEC = 60U;
// 写线程开始插入前，每个读线程至少要完成这么多次下发
constexpr uint32_t WARMUP_LAUNCH_PER_READER = 4U;
// 下发环境所用的 tiling 数据长度。DoLaunch 会把这段数据打印成十六进制，取 0 跳过打印
constexpr size_t LAUNCH_ENV_TILING_DATA_SIZE = 0;

// 异常 dump 在桩里默认打开，生产环境默认关闭。压测用例关闭它：一是贴近生产状态，二是省掉每次下发
// 时组装 dump 信息的开销
class NoDumpStub : public Adx::DumpStub {
public:
    uint64_t AdumpGetDumpSwitch(Adx::DumpType type) override
    {
        (void)type;
        return 0;
    }
};

// 当前线程本次下发使用的 tilingKey，供桩核对句柄
thread_local uint64_t g_launchTilingKey = 0;
// 要求桩对本次下发返回"句柄失效"，用于走到 DoLaunchKernel 重新取句柄的路径
thread_local bool g_failOnce = false;

aclrtFuncHandle FuncHandleOfTilingKey(uint64_t tilingKey)
{
    return reinterpret_cast<aclrtFuncHandle>(FUNC_HANDLE_KEY_BASE + tilingKey);
}

// 每个线程用自己的流，避免线程间共用
aclrtStream StreamOfThread(uint32_t threadIdx)
{
    return reinterpret_cast<aclrtStream>(static_cast<uintptr_t>(threadIdx + 1U));
}

// 桩：句柄按 tilingKey 生成；下发时核对句柄是否属于本次下发的 tilingKey
class FuncHandleRaceAclrtStub : public AclrtStub {
public:
    aclError aclrtBinaryGetFunctionByEntry(aclrtBinHandle binHandle, uint64_t funcEntry,
                                           aclrtFuncHandle* funcHandle) override
    {
        (void)binHandle;
        *funcHandle = FuncHandleOfTilingKey(funcEntry);
        return ACL_SUCCESS;
    }

    aclError aclrtLaunchKernelWithHostArgs(aclrtFuncHandle funcHandle, uint32_t blockDim, aclrtStream stream,
                                           aclrtLaunchKernelCfg* cfg, void* hostArgs, size_t argsSize,
                                           aclrtPlaceHolderInfo* placeHolderArray, size_t placeHolderNum) override
    {
        (void)blockDim;
        (void)stream;
        (void)cfg;
        (void)hostArgs;
        (void)argsSize;
        (void)placeHolderArray;
        (void)placeHolderNum;
        if (funcHandle != FuncHandleOfTilingKey(g_launchTilingKey)) {
            mismatchLaunchCount.fetch_add(1, std::memory_order_relaxed);
        }
        if (g_failOnce) {
            // 只让本次下发失败；DoLaunchKernel 重新取句柄后的重试由下一次调用成功
            g_failOnce = false;
            return ACL_ERROR_RT_INVALID_HANDLE;
        }
        return ACL_SUCCESS;
    }

    std::atomic<uint32_t> mismatchLaunchCount{0};
};

// 每个线程私有的下发环境：张量、参数上下文、tiling 输出。DoLaunch 取函数句柄之前要先组装 kernel 参数，
// 这些是组装所需的全部输入。
class LaunchEnv {
public:
    explicit LaunchEnv(uint32_t threadIdx)
    {
        op::Shape shape{1};
        aclTensor* inputTensor = executor_.AllocTensor(shape, op::DataType::DT_FLOAT16);
        aclTensor* outputTensor = executor_.AllocTensor(shape, op::DataType::DT_FLOAT16);
        ctx_ = op::MakeOpArgContext(OP_INPUT(inputTensor), OP_OUTPUT(outputTensor));

        buffer_.Init(TEST_LAUNCH_ARG_INIT_CAP, TEST_TILING_HOST_DATA_INIT_CAP);
        tilingData_ = buffer_.GetTilingDataPtr();
        tilingData_->data_ = buffer_.GetTilingDataAddr();
        // Init 只分配内存不清零，RtsArg 构造会读 data_size_，这里必须先赋初值
        tilingData_->data_size_ = LAUNCH_ENV_TILING_DATA_SIZE;
        tilingData_->capacity_ = TEST_TILING_HOST_DATA_INIT_CAP;
        tilingOutput_.tilingKey_ = &tilingKey_;
        tilingOutput_.numBlocks_ = &numBlocks_;
        tilingOutput_.tilingData_ = tilingData_;
        tilingOutput_.scheduleMode_ = &scheduleMode_;
        tilingOutput_.dynUBufSize_ = &dynUBufSize_;
        tilingOutput_.rtsArgBuffer_ = &buffer_;
        buffer_.RegisterOutputTilingDataPtr(&tilingOutput_.tilingData_);
        stream_ = StreamOfThread(threadIdx);

        launchArgInfo_ = std::make_unique<LaunchArgInfo>(false, false, ctx_);
        rtsArg_ = std::make_unique<RtsArg>(false, *launchArgInfo_, &buffer_);
        (void)rtsArg_->FillArgs();
        launchCfg_.isFatBin = true;
        launchCfg_.numBlocks = 1;
        launchCfg_.schemMode = 1;
        launchCfg_.dynUBufSize = 0;
        launchCfg_.engineType = LaunchKernelEngineType::NO_VECTOR_CORE;
    }

    ~LaunchEnv() { op::DestroyOpArgContext(ctx_); }

    LaunchEnv(const LaunchEnv&) = delete;
    LaunchEnv& operator=(const LaunchEnv&) = delete;

    // 走 DoLaunch 下发指定的 tilingKey。取函数句柄在 DoLaunch 内部（op_kernel.h 的 launchCfg.funcHandle 赋值处）
    aclnnStatus Launch(OpKernelBin& kernelBin, uint64_t tilingKey)
    {
        // 复用同一份 tiling 输出，每次下发前把长度复位
        tilingData_->data_size_ = LAUNCH_ENV_TILING_DATA_SIZE;
        g_launchTilingKey = tilingKey;
        tilingKey_ = tilingKey;
        return kernelBin.DoLaunch(&tilingOutput_, stream_, false, ctx_, tensorOffset_);
    }

    // 走 DoLaunchKernel 的失败恢复路径下发：桩第一次返回"句柄失效"，DoLaunchKernel 重置并重新初始化
    // 句柄后再取一次（op_kernel.h 中 InitFunctionHandle 之后的 GetVar），这条路径同样不持锁取句柄。
    // 它不组装 kernel 参数，比 DoLaunch 轻得多，单位时间内取句柄的次数高
    aclnnStatus LaunchWithInvalidHandle(OpKernelBin& kernelBin, uint64_t tilingKey)
    {
        g_launchTilingKey = tilingKey;
        g_failOnce = true;
        launchCfg_.tilingKey = tilingKey;
        launchCfg_.funcHandle = FuncHandleOfTilingKey(tilingKey);
        return kernelBin.DoLaunchKernel(*rtsArg_, stream_, launchCfg_);
    }

private:
    // 张量由 executor 持有，executor 要最后析构，所以声明在最前
    aclOpExecutor executor_;
    op::OpArgContext* ctx_{nullptr};
    op::internal::ExpandableRtsArgBuffer buffer_;
    op::internal::TilingData* tilingData_{nullptr};
    TilingCtxOutput tilingOutput_{};
    uint64_t tilingKey_{0};
    int64_t numBlocks_{1};
    uint8_t scheduleMode_{1};
    uint32_t dynUBufSize_{0};
    aclrtStream stream_{nullptr};
    std::vector<int32_t> tensorOffset_;
    // 失败恢复路径直接调用 DoLaunchKernel，下发参数在这里准备一次、循环中复用。
    // RtsArg 持有 LaunchArgInfo 的引用，所以 LaunchArgInfo 也要作为成员保活
    std::unique_ptr<LaunchArgInfo> launchArgInfo_;
    std::unique_ptr<RtsArg> rtsArg_;
    KernelLaunchConfig launchCfg_{};
};

// 胖包按 tilingKey 取函数句柄，才会使用 funcHandleWithTilingKey_。
// 预置 key 时 InitFunctionHandle 要调 aclrtBinaryGetFunctionByEntry 取句柄，桩是线程级的，
// 所以在哪个线程预置就要在哪个线程安装桩
std::unique_ptr<OpKernelBin> CreateFatBinWithWarmKeys(uint32_t warmKeyNum, FuncHandleRaceAclrtStub& aclrtStub)
{
    constexpr int devId = 0;
    AclrtStub::GetInstance()->Install(&aclrtStub);
    auto kernelBin = CreateFakeOpKernelBin(false, false);
    kernelBin->isFatbin_ = true;
    auto initBinHandle = [](void*& hdl) -> aclnnStatus {
        hdl = reinterpret_cast<void*>(FUNC_HANDLE_KEY_BASE);
        return ACLNN_SUCCESS;
    };
    kernelBin->binHandle_[devId].InitVar(initBinHandle);
    // 读线程只用这些已经初始化好的 tilingKey
    for (uint64_t key = 1U; key <= warmKeyNum; key++) {
        (void)kernelBin->InitFunctionHandle(true, key);
    }
    AclrtStub::GetInstance()->UnInstall();
    return kernelBin;
}

// 一次并发压测的结果，由主线程断言
struct StressResult {
    uint32_t unfinishedNum{0};       // 未在时限内结束的线程数
    uint32_t launchFailCount{0};     // 返回值不是 ACLNN_SUCCESS 的下发次数
    uint32_t mismatchLaunchCount{0}; // 下发时取到的句柄不属于本次 tilingKey 的次数
};

// 压测参数
struct StressParam {
    uint32_t readerNum{0}; // 取用已存在 tilingKey 的线程数
    uint32_t binNum{0}; // 预建的 OpKernelBin 个数。生产环境一个 OpKernel 按 dtype/format 组合持有多个 bin
    uint32_t warmKeyNum{0}; // 每个 bin 预置的 tilingKey 数，读线程只用这些 key
    uint32_t newKeyNum{0};  // 写线程在每个 bin 上首次使用的 tilingKey 数
};

// 压测线程共用的状态。有线程超时未结束时整块不释放，留存的线程访问到的仍是有效对象
struct StressShared {
    FuncHandleRaceAclrtStub aclrtStub;
    std::atomic<uint32_t> launchFailCount{0};
    // 预建的全部 bin，用例期间不增不减；写线程依次在 bins[i] 上插入新 key，读线程在 bins[currentBin] 上下发
    std::vector<std::unique_ptr<OpKernelBin>> bins;
    std::atomic<uint32_t> currentBin{0};
    // 读线程每完成一次下发就累加；写线程等读线程真正跑起来（而不是刚登记）再开始插入
    std::atomic<uint32_t> readerLaunchCount{0};
    // 写线程插完全部 bin 的新 key 后置 true，读线程看到后结束
    std::atomic<bool> insertDone{false};
    // 读线程的线程体，由具体用例指定
    void (*readerBody)(StressShared&, uint32_t);
    StressParam param{};
    uint32_t threadNum{0};
    uint32_t writerIdx{0};
};

using ThreadBody = void (*)(StressShared&, uint32_t);

struct ThreadArg {
    StressShared* shared;
    ThreadBody body;
    uint32_t threadIdx;
};

void* ThreadEntry(void* rawArg)
{
    auto* arg = static_cast<ThreadArg*>(rawArg);
    // 桩的安装是线程级的（fakeAclrtInstance_ 为 thread_local），每个工作线程都要安装
    AclrtStub::GetInstance()->Install(&arg->shared->aclrtStub);
    NoDumpStub noDumpStub;
    Adx::DumpStub::GetInstance()->Install(&noDumpStub);
    arg->body(*arg->shared, arg->threadIdx);
    Adx::DumpStub::GetInstance()->UnInstall();
    AclrtStub::GetInstance()->UnInstall();
    return nullptr;
}

// 启动全部线程并带时限等待，返回未在时限内结束的线程数。
// 不用 std::thread：带超时的等待只能在 pthread 层做，而 std::thread 析构时要求线程已经 join 或 detach，
// 否则会终止进程
uint32_t StartThreadsAndWait(StressShared& shared, ThreadBody body)
{
    std::vector<ThreadArg> threadArgs(shared.threadNum);
    std::vector<pthread_t> threadIds(shared.threadNum, pthread_t{});
    uint32_t startedNum = 0U;
    for (; startedNum < shared.threadNum; startedNum++) {
        threadArgs[startedNum] = {&shared, body, startedNum};
        if (pthread_create(&threadIds[startedNum], nullptr, ThreadEntry, &threadArgs[startedNum]) != 0) {
            break;
        }
    }
    struct timespec timeout;
    if (clock_gettime(CLOCK_REALTIME, &timeout) != 0) {
        return shared.threadNum;
    }
    timeout.tv_sec += STRESS_THREAD_TIMEOUT_SEC;
    uint32_t unfinishedNum = shared.threadNum - startedNum; // 没能启动的线程同样无法结束
    for (uint32_t i = 0U; i < startedNum; i++) {
        if (pthread_timedjoin_np(threadIds[i], nullptr, &timeout) != 0) {
            unfinishedNum++;
            (void)pthread_detach(threadIds[i]);
        }
    }
    return unfinishedNum;
}

// 压测结束后的收尾：摘取计数，并保留不能安全析构的对象
StressResult FinishStress(std::unique_ptr<StressShared> shared, uint32_t unfinishedNum)
{
    StressResult result;
    result.unfinishedNum = unfinishedNum;
    result.launchFailCount = shared->launchFailCount.load();
    result.mismatchLaunchCount = shared->aclrtStub.mismatchLaunchCount.load();
    if (unfinishedNum != 0U) {
        // 留存的线程还在使用共享状态，故意不释放
        (void)shared.release();
        return result;
    }
    if (result.launchFailCount != 0U || result.mismatchLaunchCount != 0U) {
        // 表结构可能已损坏，析构时可能崩溃；把这些表留下不释放
        for (auto& bin : shared->bins) {
            (void)bin.release();
        }
    }
    return result;
}

// 压测的公共流程：起线程、等待、收尾
// 压测的完整流程：丢弃日志、预建 bin、起线程、等待、收尾。
// 预建 bin 时每个 key 都会 InitFunctionHandle 一次并打日志，也要在丢弃作用域内
StressResult RunStress(std::unique_ptr<StressShared> shared, ThreadBody body)
{
    // 单测中日志直接写标准输出，预置和压测循环的日志量很大，期间把标准输出丢弃
    ScopedStressLogDiscard logDiscard;
    const uint32_t binNum = shared->param.binNum;
    std::vector<std::unique_ptr<OpKernelBin>>& bins = shared->bins;
    for (uint32_t i = 0U; i < binNum; i++) {
        bins.push_back(CreateFatBinWithWarmKeys(shared->param.warmKeyNum, shared->aclrtStub));
    }
    uint32_t unfinishedNum = StartThreadsAndWait(*shared, body);
    return FinishStress(std::move(shared), unfinishedNum);
}

// 断言在 TEST 里做：压测期间标准输出被丢弃，断言放进压测函数里失败信息会看不到
void ExpectStressPassed(const StressResult& result)
{
    EXPECT_EQ(result.unfinishedNum, 0U) << "有线程未在 " << STRESS_THREAD_TIMEOUT_SEC << " 秒内结束";
    EXPECT_EQ(result.launchFailCount, 0U);
    EXPECT_EQ(result.mismatchLaunchCount, 0U);
}

// 读线程持续下发"写线程正在插入新 key 的那个 bin"上已存在的 tilingKey，直到写线程插完全部新 key
// 或有线程取到错误句柄。每次下发前读一次 currentBin：写线程只会在插完一个 bin 的全部新 key 之后才切换，
// 所以读线程拿到的 bin 在这次下发期间一定不会再被写入
void RaceReaderBody(StressShared& shared, uint32_t threadIdx)
{
    const StressParam& param = shared.param;
    LaunchEnv env(threadIdx);
    const uint64_t tilingKey = threadIdx % param.warmKeyNum + 1U;
    while (!shared.insertDone.load(std::memory_order_acquire) &&
           shared.aclrtStub.mismatchLaunchCount.load(std::memory_order_relaxed) == 0U) {
        OpKernelBin& kernelBin = *shared.bins[shared.currentBin.load(std::memory_order_acquire)];
        if (env.Launch(kernelBin, tilingKey) != ACLNN_SUCCESS) {
            shared.launchFailCount.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        shared.readerLaunchCount.fetch_add(1, std::memory_order_release);
    }
}

// 写线程依次在每个 bin 上首次使用新的 tilingKey。每个 bin 从预置的 12 个 key 插到第 60 个，
// 覆盖它的前 4 次扩容（第 14、30、60 个 key 触发；桶数 13→29→59→127），之后扩容间隔越来越长，
// 换下一个 bin 重新进入扩容密集阶段
void RaceWriterBody(StressShared& shared, uint32_t threadIdx)
{
    const StressParam& param = shared.param;
    LaunchEnv env(threadIdx);
    // 读线程第一次 DoLaunch 要先组装参数，从起跑到第一次下发完成有几百微秒。等每个读线程都至少
    // 完成过一次下发再开始插入，扩容发生时读线程才真的在循环里
    while (shared.readerLaunchCount.load(std::memory_order_acquire) < param.readerNum * WARMUP_LAUNCH_PER_READER) {
    }
    for (uint32_t binIdx = 0U; binIdx < param.binNum; binIdx++) {
        if (binIdx > 0U) {
            shared.currentBin.store(binIdx, std::memory_order_release);
        }
        OpKernelBin& kernelBin = *shared.bins[binIdx];
        for (uint64_t i = 0U; i < param.newKeyNum; i++) {
            if (env.Launch(kernelBin, param.warmKeyNum + 1U + i) != ACLNN_SUCCESS) {
                shared.launchFailCount.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
        if (shared.aclrtStub.mismatchLaunchCount.load(std::memory_order_relaxed) != 0U) {
            break;
        }
    }
    shared.insertDone.store(true, std::memory_order_release);
}

// 读线程走 DoLaunchKernel 的失败恢复路径取句柄，写线程同时首次使用新的 tilingKey
void RecoveryReaderBody(StressShared& shared, uint32_t threadIdx)
{
    const StressParam& param = shared.param;
    LaunchEnv env(threadIdx);
    const uint64_t tilingKey = threadIdx % param.warmKeyNum + 1U;
    while (!shared.insertDone.load(std::memory_order_acquire) &&
           shared.aclrtStub.mismatchLaunchCount.load(std::memory_order_relaxed) == 0U) {
        OpKernelBin& kernelBin = *shared.bins[shared.currentBin.load(std::memory_order_acquire)];
        if (env.LaunchWithInvalidHandle(kernelBin, tilingKey) != ACLNN_SUCCESS) {
            shared.launchFailCount.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        shared.readerLaunchCount.fetch_add(1, std::memory_order_release);
    }
}

// 按 threadIdx 分发：写线程走 RaceWriterBody，其余线程走 readerBody。
// 线程入口只接受函数指针，读线程体通过 shared 传入
void RaceThreadBody(StressShared& shared, uint32_t threadIdx)
{
    if (threadIdx == shared.writerIdx) {
        RaceWriterBody(shared, threadIdx);
    } else {
        shared.readerBody(shared, threadIdx);
    }
}

// 各线程并发下发各自已初始化的 tilingKey，期间不插入新键
void FixedKeysThreadBody(StressShared& shared, uint32_t threadIdx)
{
    LaunchEnv env(threadIdx);
    for (uint32_t i = 0U; i < shared.param.newKeyNum; i++) {
        if (env.Launch(*shared.bins[0], threadIdx + 1U) != ACLNN_SUCCESS) {
            shared.launchFailCount.fetch_add(1, std::memory_order_relaxed);
            break;
        }
    }
}

// 压测参数。预置 12 个 key，写线程从第 13 个开始插入，每个 bin 插到第 60 个：覆盖它的前 4 次扩容
// （第 14、30、60 个 key 触发，桶数 13→29→59→127），之后扩容间隔越来越长，换下一个 bin 重新进入扩容密集阶段
constexpr uint32_t READER_NUM = 32U;
constexpr uint32_t WARM_KEY_NUM = 12U;
constexpr uint32_t NEW_KEY_NUM = 48U;
// 读线程走 DoLaunch 的用例：每次下发约 20 us，取句柄占其中不到 1%，bin 数少一些把用例控制在 1 秒内
constexpr StressParam RACE_PARAM = {READER_NUM, 16U, WARM_KEY_NUM, NEW_KEY_NUM};
// 读线程走 DoLaunchKernel 失败恢复路径的用例：每次下发只有几微秒，可以用更多 bin
constexpr StressParam RECOVERY_PARAM = {READER_NUM, 32U, WARM_KEY_NUM, NEW_KEY_NUM};
} // namespace

// 弱看护：读线程走 DoLaunch 取句柄，写线程同时首次使用新的 tilingKey。
// DoLaunch 每次下发约 20 us，取句柄只占其中不到 1%，本用例在修复前也复现不了竞态（实测 30 次全部通过）。
// 它看护的是修复后多线程走主路径下发不出错；竞态本身的复现由失败恢复路径的用例承担
TEST_F(OpKernelMultiThreadUT, ConcurrentLaunchWhileInsertingNewTilingKey)
{
    auto shared = std::make_unique<StressShared>();
    shared->param = RACE_PARAM;
    shared->bins.reserve(RACE_PARAM.binNum);
    shared->threadNum = RACE_PARAM.readerNum + 1U; // 读线程加一个写线程
    shared->writerIdx = RACE_PARAM.readerNum;
    shared->readerBody = RaceReaderBody;
    ExpectStressPassed(RunStress(std::move(shared), RaceThreadBody));
}

// 复现用例：读线程走 DoLaunchKernel 的失败恢复路径取句柄，写线程同时首次使用新的 tilingKey。
// 这条路径不组装 kernel 参数，每次下发只有几微秒，取句柄占比高。修复前实测 20 次复现 17 次：
// 多数是取到不属于本次 tilingKey 的句柄（断言失败），偶尔是访问已释放的旧桶数组导致进程崩溃。
// 崩溃同样说明竞态存在；修复后两种情况都不再发生
TEST_F(OpKernelMultiThreadUT, ConcurrentRecoveryWhileInsertingNewTilingKey)
{
    auto shared = std::make_unique<StressShared>();
    shared->param = RECOVERY_PARAM;
    shared->bins.reserve(RECOVERY_PARAM.binNum);
    shared->threadNum = RECOVERY_PARAM.readerNum + 1U; // 读线程加一个写线程
    shared->writerIdx = RECOVERY_PARAM.readerNum;
    shared->readerBody = RecoveryReaderBody;
    ExpectStressPassed(RunStress(std::move(shared), RaceThreadBody));
}

// 对照用例：多个线程并发取用各自已初始化的 tilingKey，全程不插入新 key，即稳定运行时的状态。
// 它修复前后都应通过，用来证明上面两条用例的失败来自"插入新 key 触发扩容时的并发读取"，
// 而不是多线程下发本身；同时看护修复后不扩容时的多线程下发不出错
TEST_F(OpKernelMultiThreadUT, ConcurrentLaunchWithExistingTilingKeys)
{
    constexpr uint32_t threadNum = 8U;
    constexpr uint32_t launchNumPerThread = 2000U;
    auto shared = std::make_unique<StressShared>();
    shared->param.binNum = 1U;
    shared->param.warmKeyNum = threadNum;
    shared->param.newKeyNum = launchNumPerThread;
    shared->bins.reserve(shared->param.binNum);
    shared->threadNum = threadNum;
    ExpectStressPassed(RunStress(std::move(shared), FixedKeysThreadBody));
}
