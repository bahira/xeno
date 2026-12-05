/* miniz_export.h — shim for builds outside the upstream CMake export machinery.
   Upstream generates dllexport/dllimport decorations; a static build needs none. */
#pragma once
#define MINIZ_EXPORT
#if !defined(MZ_FORCEINLINE)
#define MZ_FORCEINLINE inline
#endif
