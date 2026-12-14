/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The C entry point that releases the malloc'd text of a reply: arcadedbpy_free. Every other entry point
 * is in ArcadeNative and NativeExtras, all under the arcadedbpy_ prefix so the library can sit beside
 * ArcadeData/libarcadedb, whose arcadedb_ names are its own.
 */
package org.humemai.nativelib;

import org.graalvm.nativeimage.IsolateThread;
import org.graalvm.nativeimage.UnmanagedMemory;
import org.graalvm.nativeimage.c.function.CEntryPoint;
import org.graalvm.word.PointerBase;

public final class ArcadeLib {
  private ArcadeLib() {
  }

  /** Releases a reply text that an arcadedbpy_ entry point returned. A null pointer is ignored. */
  @CEntryPoint(name = "arcadedbpy_free")
  public static void free(final IsolateThread thread, final PointerBase ptr) {
    if (ptr.isNonNull())
      UnmanagedMemory.free(ptr);
  }
}
