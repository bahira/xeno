/* xeno_projfs_abi.h - Clean-room MIT C99 ABI definitions for Windows ProjFS.
 *
 * Matches Microsoft Learn ProjectedFSLib.h documentation (Windows 10 1809+):
 *   https://learn.microsoft.com/en-us/windows/win32/api/projectedfslib/
 * Loads ProjectedFSLib.dll dynamically at runtime so MinGW-w64 and MSVC builds
 * compile without requiring the Windows SDK projectedfslib.h header or .lib.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef XENO_PROJFS_ABI_H
#define XENO_PROJFS_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
typedef void *XENO_PRJ_CTX;
typedef void *XENO_PRJ_DIR_HANDLE;
typedef BOOLEAN XENO_PRJ_BOOL;
typedef LARGE_INTEGER XENO_PRJ_LARGE_INT;
typedef GUID XENO_PRJ_GUID;
typedef PCWSTR XENO_PRJ_PCWSTR;
typedef HRESULT XENO_PRJ_HRESULT;
#  define XENO_PRJ_CALL WINAPI
#else
typedef void *XENO_PRJ_CTX;
typedef void *XENO_PRJ_DIR_HANDLE;
typedef uint8_t XENO_PRJ_BOOL;
typedef union XENO_PRJ_LARGE_INT {
    int64_t QuadPart;
    struct {
        uint32_t LowPart;
        int32_t HighPart;
    } u;
} XENO_PRJ_LARGE_INT;
typedef struct XENO_PRJ_GUID {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t Data4[8];
} XENO_PRJ_GUID;
typedef const uint16_t *XENO_PRJ_PCWSTR;
typedef int32_t XENO_PRJ_HRESULT;
#  define XENO_PRJ_CALL
#endif

/* Pure ISO C99 compile-time assertion (avoids C11 _Static_assert). */
#define XENO_PRJ_ASSERT_JOIN2(a, b) a##b
#define XENO_PRJ_ASSERT_JOIN(a, b) XENO_PRJ_ASSERT_JOIN2(a, b)
#define XENO_PRJ_STATIC_ASSERT(cond, name) \
    typedef char XENO_PRJ_ASSERT_JOIN(xeno_prj_sa_, name)[(cond) ? 1 : -1]

/* Enumerations from Microsoft Learn ProjectedFSLib.h documentation. */
enum {
    XENO_PRJ_PLACEHOLDER_ID_LENGTH = 128
};

enum {
    XENO_PRJ_CB_DATA_FLAG_ENUM_RESTART_SCAN = 0x00000001u,
    XENO_PRJ_CB_DATA_FLAG_ENUM_RETURN_SINGLE_ENTRY = 0x00000002u
};

enum {
    XENO_PRJ_FLAG_NONE = 0x00000000u,
    XENO_PRJ_FLAG_USE_NEGATIVE_PATH_CACHE = 0x00000001u
};

typedef struct XENO_PRJ_PLACEHOLDER_VERSION_INFO {
    uint8_t ProviderID[XENO_PRJ_PLACEHOLDER_ID_LENGTH];
    uint8_t ContentID[XENO_PRJ_PLACEHOLDER_ID_LENGTH];
} XENO_PRJ_PLACEHOLDER_VERSION_INFO;

typedef struct XENO_PRJ_FILE_BASIC_INFO {
    XENO_PRJ_BOOL IsDirectory;
    int64_t FileSize;
    XENO_PRJ_LARGE_INT CreationTime;
    XENO_PRJ_LARGE_INT LastAccessTime;
    XENO_PRJ_LARGE_INT LastWriteTime;
    XENO_PRJ_LARGE_INT ChangeTime;
    uint32_t FileAttributes;
} XENO_PRJ_FILE_BASIC_INFO;

typedef struct XENO_PRJ_PLACEHOLDER_INFO {
    XENO_PRJ_FILE_BASIC_INFO FileBasicInfo;
    struct {
        uint32_t EaBufferSize;
        uint32_t OffsetToFirstEa;
    } EaInformation;
    struct {
        uint32_t SecurityBufferSize;
        uint32_t OffsetToSecurityDescriptor;
    } SecurityInformation;
    struct {
        uint32_t StreamsInfoBufferSize;
        uint32_t OffsetToFirstStreamInfo;
    } StreamsInformation;
    XENO_PRJ_PLACEHOLDER_VERSION_INFO VersionInfo;
    uint8_t VariableData[1];
} XENO_PRJ_PLACEHOLDER_INFO;

typedef struct XENO_PRJ_CALLBACK_DATA {
    uint32_t Size;
    uint32_t Flags;
    XENO_PRJ_CTX NamespaceVirtualizationContext;
    int32_t CommandId;
    XENO_PRJ_GUID FileId;
    XENO_PRJ_GUID DataStreamId;
    XENO_PRJ_PCWSTR FilePathName;
    XENO_PRJ_PLACEHOLDER_VERSION_INFO *VersionInfo;
    uint32_t TriggeringProcessId;
    XENO_PRJ_PCWSTR TriggeringProcessImageFileName;
    void *InstanceContext;
} XENO_PRJ_CALLBACK_DATA;

typedef XENO_PRJ_HRESULT (XENO_PRJ_CALL *XENO_PRJ_START_DIR_ENUM_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData,
    const XENO_PRJ_GUID *enumerationId);

typedef XENO_PRJ_HRESULT (XENO_PRJ_CALL *XENO_PRJ_END_DIR_ENUM_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData,
    const XENO_PRJ_GUID *enumerationId);

typedef XENO_PRJ_HRESULT (XENO_PRJ_CALL *XENO_PRJ_GET_DIR_ENUM_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData,
    const XENO_PRJ_GUID *enumerationId,
    XENO_PRJ_PCWSTR searchExpression,
    XENO_PRJ_DIR_HANDLE dirEntryBufferHandle);

typedef XENO_PRJ_HRESULT (XENO_PRJ_CALL *XENO_PRJ_GET_PLACEHOLDER_INFO_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData);

typedef XENO_PRJ_HRESULT (XENO_PRJ_CALL *XENO_PRJ_GET_FILE_DATA_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData,
    uint64_t byteOffset,
    uint32_t length);

typedef XENO_PRJ_HRESULT (XENO_PRJ_CALL *XENO_PRJ_QUERY_FILE_NAME_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData);

typedef XENO_PRJ_HRESULT (XENO_PRJ_CALL *XENO_PRJ_NOTIFICATION_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData,
    XENO_PRJ_BOOL isDirectory,
    uint32_t notification,
    XENO_PRJ_PCWSTR destinationFileName,
    void *operationParameters);

typedef void (XENO_PRJ_CALL *XENO_PRJ_CANCEL_COMMAND_CB)(
    const XENO_PRJ_CALLBACK_DATA *callbackData);

typedef struct XENO_PRJ_CALLBACKS {
    XENO_PRJ_START_DIR_ENUM_CB StartDirectoryEnumerationCallback;
    XENO_PRJ_END_DIR_ENUM_CB EndDirectoryEnumerationCallback;
    XENO_PRJ_GET_DIR_ENUM_CB GetDirectoryEnumerationCallback;
    XENO_PRJ_GET_PLACEHOLDER_INFO_CB GetPlaceholderInfoCallback;
    XENO_PRJ_GET_FILE_DATA_CB GetFileDataCallback;
    XENO_PRJ_QUERY_FILE_NAME_CB QueryFileNameCallback;
    XENO_PRJ_NOTIFICATION_CB NotificationCallback;
    XENO_PRJ_CANCEL_COMMAND_CB CancelCommandCallback;
} XENO_PRJ_CALLBACKS;

typedef struct XENO_PRJ_STARTVIRTUALIZING_OPTIONS {
    uint32_t Flags;
    uint32_t PoolThreadCount;
    uint32_t ConcurrentThreadCount;
    void *NotificationMappings;
    uint32_t NotificationMappingsCount;
} XENO_PRJ_STARTVIRTUALIZING_OPTIONS;

typedef struct XENO_PRJ_VIRTUALIZATION_INSTANCE_INFO {
    XENO_PRJ_GUID InstanceID;
    uint32_t WriteAlignment;
} XENO_PRJ_VIRTUALIZATION_INSTANCE_INFO;

/* ABI layout assertions for Windows x86_64 LLP64 / portable LP64 check. */
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_GUID) == 16, guid_size_16);
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_PLACEHOLDER_VERSION_INFO) == 256, ver_info_size_256);
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_FILE_BASIC_INFO) == 56, basic_info_size_56);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_FILE_BASIC_INFO, FileSize) == 8, basic_info_off_size);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_FILE_BASIC_INFO, FileAttributes) == 48, basic_info_off_attr);
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_PLACEHOLDER_INFO) == 344, placeholder_info_size_344);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_PLACEHOLDER_INFO, VersionInfo) == 80, placeholder_off_ver);
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_VIRTUALIZATION_INSTANCE_INFO) == 20, virt_info_size_20);

#if defined(__x86_64__) || defined(_M_X64)
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_CALLBACK_DATA) == 96, cb_data_size_96);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_CALLBACK_DATA, FileId) == 20, cb_data_off_fileid);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_CALLBACK_DATA, FilePathName) == 56, cb_data_off_path);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_CALLBACK_DATA, VersionInfo) == 64, cb_data_off_ver);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_CALLBACK_DATA, TriggeringProcessImageFileName) == 80, cb_data_off_img);
XENO_PRJ_STATIC_ASSERT(offsetof(XENO_PRJ_CALLBACK_DATA, InstanceContext) == 88, cb_data_off_ctx);
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_CALLBACKS) == 64, callbacks_size_64);
XENO_PRJ_STATIC_ASSERT(sizeof(XENO_PRJ_STARTVIRTUALIZING_OPTIONS) == 32, opts_size_32);
#endif

#ifdef _WIN32
typedef HRESULT (WINAPI *XENO_FN_PrjMarkDirectoryAsPlaceholder)(
    PCWSTR rootPathName,
    PCWSTR targetPathName,
    const XENO_PRJ_PLACEHOLDER_VERSION_INFO *versionInfo,
    const GUID *virtualizationInstanceID);

typedef HRESULT (WINAPI *XENO_FN_PrjStartVirtualizing)(
    PCWSTR virtualizationRootPath,
    const XENO_PRJ_CALLBACKS *callbacks,
    const void *instanceContext,
    const XENO_PRJ_STARTVIRTUALIZING_OPTIONS *options,
    XENO_PRJ_CTX *namespaceVirtualizationContext);

typedef void (WINAPI *XENO_FN_PrjStopVirtualizing)(
    XENO_PRJ_CTX namespaceVirtualizationContext);

typedef HRESULT (WINAPI *XENO_FN_PrjWritePlaceholderInfo)(
    XENO_PRJ_CTX namespaceVirtualizationContext,
    PCWSTR destinationFileName,
    const XENO_PRJ_PLACEHOLDER_INFO *placeholderInfo,
    UINT32 placeholderInfoSize);

typedef HRESULT (WINAPI *XENO_FN_PrjWriteFileData)(
    XENO_PRJ_CTX namespaceVirtualizationContext,
    const GUID *dataStreamId,
    void *buffer,
    UINT64 byteOffset,
    UINT32 length);

typedef void *(WINAPI *XENO_FN_PrjAllocateAlignedBuffer)(
    XENO_PRJ_CTX namespaceVirtualizationContext,
    size_t size);

typedef void (WINAPI *XENO_FN_PrjFreeAlignedBuffer)(void *buffer);

typedef HRESULT (WINAPI *XENO_FN_PrjFillDirEntryBuffer)(
    PCWSTR fileName,
    XENO_PRJ_FILE_BASIC_INFO *fileBasicInfo,
    XENO_PRJ_DIR_HANDLE dirEntryBufferHandle);

typedef HRESULT (WINAPI *XENO_FN_PrjGetVirtualizationInstanceInfo)(
    XENO_PRJ_CTX namespaceVirtualizationContext,
    XENO_PRJ_VIRTUALIZATION_INSTANCE_INFO *virtualizationInstanceInfo);

typedef int (WINAPI *XENO_FN_PrjFileNameCompare)(
    PCWSTR fileName1,
    PCWSTR fileName2);

typedef BOOLEAN (WINAPI *XENO_FN_PrjFileNameMatch)(
    PCWSTR fileNameToCheck,
    PCWSTR pattern);

typedef BOOLEAN (WINAPI *XENO_FN_PrjDoesNameContainWildCards)(
    PCWSTR fileName);

typedef struct XenoPrjApi {
    HMODULE dll;
    XENO_FN_PrjMarkDirectoryAsPlaceholder MarkDirectoryAsPlaceholder;
    XENO_FN_PrjStartVirtualizing StartVirtualizing;
    XENO_FN_PrjStopVirtualizing StopVirtualizing;
    XENO_FN_PrjWritePlaceholderInfo WritePlaceholderInfo;
    XENO_FN_PrjWriteFileData WriteFileData;
    XENO_FN_PrjAllocateAlignedBuffer AllocateAlignedBuffer;
    XENO_FN_PrjFreeAlignedBuffer FreeAlignedBuffer;
    XENO_FN_PrjFillDirEntryBuffer FillDirEntryBuffer;
    XENO_FN_PrjGetVirtualizationInstanceInfo GetVirtualizationInstanceInfo;
    XENO_FN_PrjFileNameCompare FileNameCompare;
    XENO_FN_PrjFileNameMatch FileNameMatch;
    XENO_FN_PrjDoesNameContainWildCards DoesNameContainWildCards;
} XenoPrjApi;

static inline int xeno_prj_resolve(HMODULE mod, const char *name, void *dst_fn_ptr, size_t sz) {
    FARPROC p = GetProcAddress(mod, name);
    if (!p) return -1;
    memcpy(dst_fn_ptr, &p, sz);
    return 0;
}

static inline void xeno_prj_unload(XenoPrjApi *api) {
    if (!api) return;
    if (api->dll) FreeLibrary(api->dll);
    memset(api, 0, sizeof(*api));
}

static inline int xeno_prj_load(XenoPrjApi *api) {
    if (!api) return -1;
    memset(api, 0, sizeof(*api));
    api->dll = LoadLibraryW(L"ProjectedFSLib.dll");
    if (!api->dll) return -2;
#define XENO_LOAD_PRJ(field, sym) \
    if (xeno_prj_resolve(api->dll, sym, &api->field, sizeof(api->field)) != 0) { \
        xeno_prj_unload(api); \
        return -3; \
    }
    XENO_LOAD_PRJ(MarkDirectoryAsPlaceholder, "PrjMarkDirectoryAsPlaceholder");
    XENO_LOAD_PRJ(StartVirtualizing, "PrjStartVirtualizing");
    XENO_LOAD_PRJ(StopVirtualizing, "PrjStopVirtualizing");
    XENO_LOAD_PRJ(WritePlaceholderInfo, "PrjWritePlaceholderInfo");
    XENO_LOAD_PRJ(WriteFileData, "PrjWriteFileData");
    XENO_LOAD_PRJ(AllocateAlignedBuffer, "PrjAllocateAlignedBuffer");
    XENO_LOAD_PRJ(FreeAlignedBuffer, "PrjFreeAlignedBuffer");
    XENO_LOAD_PRJ(FillDirEntryBuffer, "PrjFillDirEntryBuffer");
    XENO_LOAD_PRJ(GetVirtualizationInstanceInfo, "PrjGetVirtualizationInstanceInfo");
    XENO_LOAD_PRJ(FileNameCompare, "PrjFileNameCompare");
    XENO_LOAD_PRJ(FileNameMatch, "PrjFileNameMatch");
    XENO_LOAD_PRJ(DoesNameContainWildCards, "PrjDoesNameContainWildCards");
#undef XENO_LOAD_PRJ
    return 0;
}
#endif /* _WIN32 */

#endif /* XENO_PROJFS_ABI_H */
