/* Exists to exercise include resolution and the binary-cache mtime
   invalidation path, not for reuse. */
#pragma once

inline float madd(float a, float b, float scale)
{
	return a * scale + b;
}
