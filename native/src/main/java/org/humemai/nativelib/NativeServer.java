/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * The in-process server entry points (arcadedbpy_server_*), apart from ArcadeNative so that a build without the server modules
 * leaves this one file out (native/pom.xml, profile no-server: ArcadeData/arcadedb-python#635).
 */
package org.humemai.nativelib;

import static org.humemai.nativelib.ArcadeNative.IDS;
import static org.humemai.nativelib.ArcadeNative.OK;
import static org.humemai.nativelib.ArcadeNative.err;
import static org.humemai.nativelib.ArcadeNative.out;
import static org.humemai.nativelib.ArcadeNative.registered;
import static org.humemai.nativelib.ArcadeNative.str;

import com.arcadedb.ContextConfiguration;
import com.arcadedb.GlobalConfiguration;
import com.arcadedb.database.Database;
import com.arcadedb.server.ArcadeDBServer;
import org.graalvm.nativeimage.IsolateThread;
import org.graalvm.nativeimage.c.function.CEntryPoint;
import org.graalvm.nativeimage.c.type.CCharPointer;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public final class NativeServer {
  private static final Map<Long, ArcadeDBServer> SERVERS = new ConcurrentHashMap<>();

  private NativeServer() {
  }

  /**
   * config: {"settings":{"arcadedb.x.y":value,..},"host":"localhost"}: every listener host setting that defaults to all
   * interfaces and is absent from settings is set to host (the bindings never expose a listener unasked).
   */
  @CEntryPoint(name = "arcadedbpy_server_start")
  @SuppressWarnings("unchecked")
  public static CCharPointer serverStart(final IsolateThread thread, final CCharPointer configJson) {
    ArcadeDBServer server = null;
    try {
      final Map<String, Object> cfg = (Map<String, Object>) Json.parse(str(configJson));
      final Map<String, Object> settings = (Map<String, Object>) cfg.get("settings");
      final String host = (String) cfg.get("host");
      final ContextConfiguration config = new ContextConfiguration();
      if (host != null)
        for (final GlobalConfiguration setting : GlobalConfiguration.values()) {
          final String key = setting.getKey();
          final Object def = setting.getDefValue();
          if (key.endsWith(".host") && ("0.0.0.0".equals(def) || "::".equals(def)) && !settings.containsKey(key))
            config.setValue(key, host);
        }
      for (final Map.Entry<String, Object> e : settings.entrySet())
        config.setValue(e.getKey(), e.getValue());
      server = new ArcadeDBServer(config);
      server.start();
      final long id = IDS.getAndIncrement();
      SERVERS.put(id, server);
      return out("{\"ok\":true,\"h\":" + id + "}");
    } catch (final Throwable t) {
      if (server != null)
        try {
          server.stop();
        } catch (final Throwable ignored) {
          // the start error is what the caller needs
        }
      return err(t);
    }
  }

  @CEntryPoint(name = "arcadedbpy_server_stop")
  public static CCharPointer serverStop(final IsolateThread thread, final long id) {
    try {
      final ArcadeDBServer server = SERVERS.remove(id);
      if (server != null)
        server.stop();
      return OK();
    } catch (final Throwable t) {
      return err(t);
    }
  }

  /** create 0: getDatabase(name); 1: getDatabase(name, true, true). */
  @CEntryPoint(name = "arcadedbpy_server_db")
  public static CCharPointer serverDb(final IsolateThread thread, final long id, final CCharPointer name, final int create) {
    try {
      final ArcadeDBServer server = SERVERS.get(id);
      if (server == null)
        throw new IllegalArgumentException("unknown server " + id);
      final Database db = create != 0 ? server.getDatabase(str(name), true, true) : server.getDatabase(str(name));
      return out(registered(db));
    } catch (final Throwable t) {
      return err(t);
    }
  }
}
