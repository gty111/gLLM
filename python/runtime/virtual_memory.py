"""CUDA and HIP driver operations used by the shared GPU VMM allocator."""

from __future__ import annotations


class CudaVirtualMemory:
    credit_warmup_mapping_on_commit = True

    def __init__(self, device: int):
        from cuda.bindings import driver

        self.driver = driver
        self.prop = driver.CUmemAllocationProp()
        self.prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self.prop.location.id = device
        self.access = driver.CUmemAccessDesc()
        self.access.location.type = self.prop.location.type
        self.access.location.id = device
        self.access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.granularity = int(self._check(driver.cuMemGetAllocationGranularity(
            self.prop, driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        )))

    def _check(self, result):
        err, *values = result
        if err != self.driver.CUresult.CUDA_SUCCESS:
            _, name = self.driver.cuGetErrorName(err)
            raise RuntimeError(f"CUDA driver error: {name.decode() if name else err}")
        return values[0] if values else None

    def reserve(self, size):
        return int(self._check(self.driver.cuMemAddressReserve(size, self.granularity, 0, 0)))

    def free_address(self, ptr, size):
        self._check(self.driver.cuMemAddressFree(ptr, size))

    def create(self, size):
        return self._check(self.driver.cuMemCreate(size, self.prop, 0))

    def release(self, handle):
        self._check(self.driver.cuMemRelease(handle))

    def map(self, ptr, size, handle):
        self._check(self.driver.cuMemMap(ptr, size, 0, handle, 0))

    def set_access(self, ptr, size):
        self._check(self.driver.cuMemSetAccess(ptr, size, [self.access], 1))

    def unmap(self, ptr, size):
        self._check(self.driver.cuMemUnmap(ptr, size))

    def host_alloc(self, size):
        return int(self._check(self.driver.cuMemAllocHost(size)))

    def host_free(self, ptr):
        self._check(self.driver.cuMemFreeHost(ptr))

    def copy_to_host(self, dst, src, size):
        self._check(self.driver.cuMemcpyDtoH(dst, src, size))

    def copy_to_device(self, dst, src, size):
        self._check(self.driver.cuMemcpyHtoD(dst, src, size))

    def zero(self, ptr, size):
        self._check(self.driver.cuMemsetD8(ptr, 0, size))


class HipVirtualMemory:
    # ROCm 7.2 can keep unmapped VRAM charged until its VA is freed.
    credit_warmup_mapping_on_commit = False

    def __init__(self, device: int):
        from hip import hip

        self.driver = hip
        supported = self._check(hip.hipDeviceGetAttribute(
            hip.hipDeviceAttribute_t.hipDeviceAttributeVirtualMemoryManagementSupported, device,
        ))
        if not supported:
            raise RuntimeError(f"HIP device {device} does not support virtual memory management")
        self.prop = hip.hipMemAllocationProp()
        self.prop.type = hip.hipMemAllocationType.hipMemAllocationTypePinned
        self.prop.location.type = hip.hipMemLocationType.hipMemLocationTypeDevice
        self.prop.location.id = device
        self.access = hip.hipMemAccessDesc()
        self.access.location.type = self.prop.location.type
        self.access.location.id = device
        self.access.flags = hip.hipMemAccessFlags.hipMemAccessFlagsProtReadWrite
        self.granularity = int(self._check(hip.hipMemGetAllocationGranularity(
            self.prop, hip.hipMemAllocationGranularity_flags.hipMemAllocationGranularityMinimum,
        )))

    def _check(self, result):
        err, *values = result
        if err != self.driver.hipError_t.hipSuccess:
            raise RuntimeError(f"HIP driver error: {err.name}")
        return values[0] if values else None

    def reserve(self, size):
        return int(self._check(self.driver.hipMemAddressReserve(size, self.granularity, 0, 0)))

    def free_address(self, ptr, size):
        self._check(self.driver.hipMemAddressFree(ptr, size))

    def create(self, size):
        return self._check(self.driver.hipMemCreate(size, self.prop, 0))

    def release(self, handle):
        self._check(self.driver.hipMemRelease(handle))

    def map(self, ptr, size, handle):
        self._check(self.driver.hipMemMap(ptr, size, 0, handle, 0))

    def set_access(self, ptr, size):
        self._check(self.driver.hipMemSetAccess(ptr, size, self.access, 1))

    def unmap(self, ptr, size):
        self._check(self.driver.hipMemUnmap(ptr, size))

    def host_alloc(self, size):
        return int(self._check(self.driver.hipHostMalloc(size, 0)))

    def host_free(self, ptr):
        self._check(self.driver.hipHostFree(ptr))

    def copy_to_host(self, dst, src, size):
        self._check(self.driver.hipMemcpy(dst, src, size, self.driver.hipMemcpyKind.hipMemcpyDeviceToHost))

    def copy_to_device(self, dst, src, size):
        self._check(self.driver.hipMemcpy(dst, src, size, self.driver.hipMemcpyKind.hipMemcpyHostToDevice))

    def zero(self, ptr, size):
        self._check(self.driver.hipMemset(ptr, 0, size))
