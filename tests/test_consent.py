"""The consent for the cloud on every path: the key is in the environment all the time, and

  - without the consent (the setting ``cloud``, LIM_GRAPH_CLOUD) nothing is asked: no request to the cloud stub, no request
    anywhere else, no key in the environment of qmd;
  - with it the very same call does reach the cloud stub — so the silence above is the consent and not a broken path.

The paths: recall, rebuild, reembed, refresh, lim-docs, the doctor, both calibrations, eval.py and ``register()`` with the adapter
of qmd. The memory is the invented one of eval/demo in a temporary home; the cloud is the stand-in of eval/demo/stubs.py behind a
counter. Every request of the process passes ``Wire``: an address that is not this machine is an error.

Run: cd tests && python3 -m unittest test_consent
"""
from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import shlex
import shutil
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
sys.dont_write_bytecode = True
for p in (PLUGIN, PLUGIN / "eval", PLUGIN / "eval" / "demo"):
    sys.path.insert(0, str(p))
from limgraph import core, doctor, embed_proxy, relevance, secrets  # noqa: E402
from limgraph import docs as doclib  # noqa: E402
import calibrate_facts  # noqa: E402
import calibrate_rerank  # noqa: E402
import run as demo  # noqa: E402
import stubs  # noqa: E402

KEY = "OPENROUTER_API_KEY"
VALUE = "a-stand-in-for-the-key"
QUESTION = "who looks after the pumps"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(path)))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Wire:
    """Every request urllib makes in this process, by its address; one that leaves the machine is refused."""

    def __init__(self):
        self.asked: list = []
        self._open = urllib.request.OpenerDirector.open

    def patch(self):
        wire = self

        def opened(opener, req, *args, **kwargs):
            url = req if isinstance(req, str) else req.full_url
            wire.asked.append(url)
            if not url.startswith("http://127.0.0.1:"):
                raise AssertionError("a request leaves the machine: " + url)
            return wire._open(opener, req, *args, **kwargs)
        return mock.patch.object(urllib.request.OpenerDirector, "open", opened)


class Consent(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="lim-consent-")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "home"
        (self.home / "lim-graph").mkdir(parents=True)
        demo.build_memory(self.home)
        demo.copy_notes(Path(tmp.name) / "shelf")
        demo.build_index(Path(tmp.name) / "shelf", self.home)
        self.qmd_log = self.home / "qmd.log"
        qmd = self.home / "qmd"
        qmd.write_text("#!/bin/sh\necho \"$1 ${%s:+key}\" >> %s\ncase \"$1\" in update|embed) exit 0;; esac\nexec %s -S %s \"$@\"\n"
                       % (KEY, shlex.quote(str(self.qmd_log)), shlex.quote(sys.executable), shlex.quote(str(PLUGIN / "eval" / "demo" / "stub_qmd.py"))),
                       encoding="utf-8")
        qmd.chmod(0o755)
        self.qmd = str(qmd)
        server, url = stubs.serve()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = url
        self.floor()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LIM_", "RERANK_")) and not k.lower().endswith("_proxy")}
        env.update({"HOME": str(self.home), "HERMES_HOME": str(self.home), "XDG_CACHE_HOME": str(self.home / "cache"),
                    "XDG_CONFIG_HOME": str(self.home / "config"), "LIM_QMD_CLI": shlex.quote(self.qmd), "LIM_EVAL_WORKERS": "1", KEY: VALUE})
        self.wire = Wire()
        for patcher in (mock.patch.dict(os.environ, env, clear=True), mock.patch.object(secrets, "_ENV", {}), self.wire.patch(),
                        # the addresses of the cloud are the stand-in: with the consent the calls have where to go
                        mock.patch.dict(core.DEFAULTS, {"cloud_embedding_url": url + "/embeddings", "cloud_embedding_dim": 0})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def floor(self, **over) -> None:
        cfg = {"rerank": {"endpoint": self.url + "/rerank", "model": "stand-in"}, "floors_cloud": demo.FLOORS, **demo.FLOORS, **over}
        (self.home / "lim-graph" / "relevance.json").write_text(json.dumps(cfg), encoding="utf-8")

    def service(self, **settings) -> core.Service:
        return core.Service(settings={"qmd_cli": self.qmd, "auto_rebuild": False, **settings})

    def quiet(self, call):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            result = call()
        return result, out.getvalue()

    def seen(self) -> tuple:
        """(the paths asked over http since the last look, did qmd get the key)."""
        paths = sorted({u[len(self.url):] for u in self.wire.asked})
        self.wire.asked.clear()
        log = self.qmd_log.read_text(encoding="utf-8") if self.qmd_log.exists() else ""
        self.qmd_log.unlink(missing_ok=True)
        return paths, "key" in log

    def both(self, call, expected: list, qmd: bool) -> tuple:
        """``call`` without the consent — silence; with LIM_GRAPH_CLOUD=1 — ``expected`` paths and, for ``qmd``, the key in its
        environment. Returns the two results."""
        self.seen()
        off = self.quiet(call)
        self.assertEqual(self.seen(), ([], False), off)
        with mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):
            on = self.quiet(call)
        self.assertEqual(self.seen(), (expected, qmd), on)
        return off, on

    # ---- the switch -----------------------------------------------------------------------------------------
    def test_only_a_clear_yes_is_a_consent(self):
        self.assertIs(core.DEFAULTS["cloud"], False)
        for value in (None, "", False, "false", "no", "0", 0, 2, "maybe", [], {}):
            self.assertFalse(secrets.cloud_allowed(value), repr(value))
            self.assertEqual(secrets.api_key(KEY, value), "", repr(value))
        for value in (True, "true", " Yes ", "on", "1", 1):
            self.assertTrue(secrets.cloud_allowed(value), repr(value))
            self.assertEqual(secrets.api_key(KEY, value), VALUE, repr(value))
        with mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):
            self.assertEqual((secrets.api_key(KEY), secrets.api_key(KEY, False)), (VALUE, ""))        # the setting wins over the variable
        with mock.patch.object(secrets, "_ENV", None):
            secrets.api_key("LIM_TEST_ABSENT")
            self.assertIsNone(secrets._ENV)                                                          # the environment file of Hermes is not even opened

    def test_qmd_gets_the_key_with_the_consent_alone(self):
        self.assertNotIn(KEY, secrets.qmd_env())
        self.assertEqual(secrets.qmd_env()["HERMES_HOME"], str(self.home))                             # the rest of the environment is there
        self.assertEqual(secrets.qmd_env(cloud=True)[KEY], VALUE)

    # ---- the paths ------------------------------------------------------------------------------------------
    def test_recall(self):
        def call(**settings):
            svc = self.service(**settings)
            svc.rebuild()
            return svc.recall(QUESTION, limit=5)
        (off, _), (on, _) = self.both(call, ["/embeddings", "/rerank"], True)
        self.assertEqual(off["relevance_filter"], "unavailable")                                       # unfiltered, and it says so
        self.assertTrue(any("no embedder is configured" in n for n in off["notes"]), off["notes"])
        self.assertEqual(on["relevance_filter"], "on")
        self.quiet(lambda: call(cloud=True))                                                           # the setting alone, as in the gateway
        self.assertEqual(self.seen(), (["/embeddings", "/rerank"], True))
        with mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):
            self.quiet(lambda: call(cloud=False))
        self.assertEqual(self.seen(), ([], False))

    def test_the_consent_without_a_key_is_said(self):
        with mock.patch.dict(os.environ, {KEY: "", "LIM_GRAPH_CLOUD": "1"}):
            svc = self.service()
            svc.rebuild()
            r, _ = self.quiet(lambda: svc.recall(QUESTION, limit=5))
        self.assertEqual(self.seen(), ([], False))
        self.assertIn("no key " + KEY, r["relevance_warning"] if "relevance_warning" in r else json.dumps(r, ensure_ascii=False))

    def test_the_address_of_the_cloud_under_a_local_name_is_still_the_cloud(self):
        self.floor(endpoint=self.url + "/rerank")
        svc = self.service(embedding_url=self.url + "/embeddings", embedding_model="stand-in")
        svc.rebuild()
        self.quiet(lambda: svc.recall(QUESTION, limit=5))
        self.assertEqual(self.seen(), ([], False))

    def test_reembed_and_rebuild(self):
        (off, _), (on, _) = self.both(lambda: self.service().reembed(), ["/embeddings"], False)
        self.assertTrue(off["error"])
        self.assertFalse(on.get("error"), on)
        named = lambda: self.service().reembed(force=True, model=core.DEFAULTS["cloud_embedding_model"])        # noqa: E731
        self.both(named, ["/embeddings"], False)                                                        # the cloud asked for by name
        c = demo.sqlite3.connect(self.home / "memory_store.db")                                           # a changed fact: a started set is maintained by the rebuild
        c.execute("update facts set content = content || ' today'")
        c.execute("update fact_versions set content = content || ' today' where status = 'current'")
        c.commit()
        c.close()
        self.both(lambda: self.service().rebuild(), ["/embeddings"], False)

    def test_refresh(self):
        (off, _), _ = self.both(lambda: self.service().refresh_index(), [], True)
        self.assertEqual((off["update"]["code"], off["embed"]["code"]), (0, 0))                          # qmd itself ran

    def test_the_library_and_lim_docs(self):
        self.both(lambda: doclib.lookup([self.qmd], "quiet hours", collections=("notes",)), ["/rerank"], True)
        docs = load("lim_docs_consent", PLUGIN / "scripts" / "lim-docs")
        ask = lambda: docs.main(["quiet hours", "-c", "notes"])                                            # noqa: E731
        (off, text), (on, _) = self.both(ask, ["/rerank"], True)
        self.assertEqual((off, on), (docs.FILTER_DOWN, docs.OK), text)
        self.assertIn("no reranker is configured", text)
        settings = self.home / "settings.json"
        with mock.patch.dict(os.environ, {"LIM_GRAPH_SETTINGS": str(settings)}):
            settings.write_text('{"cloud": true}', encoding="utf-8")                                      # the file of the settings is a consent as well
            self.assertEqual(self.quiet(ask)[0], docs.OK)
            self.assertEqual(self.seen(), (["/rerank"], True))
            settings.write_text('{"cloud": false}', encoding="utf-8")
            with mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):
                self.assertEqual(self.quiet(ask)[0], docs.FILTER_DOWN)
            self.assertEqual(self.seen(), ([], False))
            settings.write_text("not json", encoding="utf-8")
            self.assertEqual(self.quiet(ask)[0], docs.QMD_DOWN)

    def test_the_doctor(self):
        evals = self.home / "eval"
        evals.mkdir()
        (evals / "negatives.tsv").write_text("x1\twhat is the name of the cat?\t\tnot in memory\tno-answer\n", encoding="utf-8")
        (evals / "questions.tsv").write_text("d1\twhen are the quiet hours?\tnote:quiet-hours\t\tfact\n", encoding="utf-8")     # the control search for a note
        with mock.patch.dict(os.environ, {"LIM_DOCTOR_EVAL_DIR": str(evals)}):
            (_, off), (_, on) = self.both(lambda: doctor.main(["--layers", "services,search,graph,negatives", "--json"]),
                                          ["/embeddings", "/rerank"], True)
        self.assertIn("the control note is found", off)                                                    # that search ran as well
        self.assertIn("the cloud is off", off)
        self.assertNotIn("the cloud is off", on)
        self.assertNotIn(VALUE, off + on)

    def test_the_doctor_asks_a_local_reranker_that_is_configured(self):
        self.floor(endpoint=self.url + "/rerank", rerank={"model": ""})
        check = doctor.rerank_check(doctor.Ctx(self.home, False, False))
        self.assertEqual((check["status"], self.seen()[0]), (doctor.OK, ["/rerank"]), check)

    def test_the_calibrations(self):
        sets = {"questions": demo.HERE / "questions.tsv", "negatives": demo.HERE / "negatives.tsv"}
        with mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):
            self.assertFalse(self.service().reembed().get("error"))                                        # the set of the cloud model is there, the consent is gone again
        (off, _), (on, _) = self.both(lambda: calibrate_facts.run(limit=2, **sets), ["/embeddings"], False)
        self.assertIn("LIM_GRAPH_CLOUD=1", off["error"])
        self.assertIsNone(on["error"])
        with self.assertRaisesRegex(ValueError, "the cloud is off"):
            calibrate_facts.run(model=core.DEFAULTS["cloud_embedding_model"], **sets)
        numbers = iter(range(9))
        rerank = lambda **kw: calibrate_rerank.run(limit=2, out=self.home / f"c{next(numbers)}.json", **sets, **kw)        # noqa: E731
        (off, _), (on, _) = self.both(rerank, ["/embeddings", "/rerank"], True)
        self.assertEqual((off["ok"], on["ok"]), (False, True), (off, on))
        self.assertIn("the cloud is off", off["error"])
        with mock.patch.dict(os.environ, {"LIM_GRAPH_CLOUD": "1"}):                                        # a dry run asks nothing even with the consent
            dry, _ = self.quiet(lambda: rerank(dry_run=True))
        self.assertEqual((dry["ok"], dry["cloud_calls"], self.seen()), (True, 0, ([], False)), dry)

    def test_the_measurement(self):
        measure = load("lim_eval_consent", PLUGIN / "eval" / "eval.py")
        kept = Path(tempfile.mkdtemp(prefix=".test-", dir=PLUGIN / "eval"))                               # eval.py keeps a reference inside eval/ only
        self.addCleanup(shutil.rmtree, kept, ignore_errors=True)
        questions = self.home / "q.tsv"
        questions.write_text("d02\twho looks after the pumps\tfact:3\tplain fact\tfact\n", encoding="utf-8")
        negatives = self.home / "n.tsv"
        negatives.write_text("n1\twhat is the name of the cat\t\tnot in memory\tno-answer\n", encoding="utf-8")
        argv = ["--questions", str(questions), "--negatives", str(negatives), "--baseline", str(kept / "baseline.json"),
                "--report", str(self.home / "report.md")]
        (off, text), _ = self.both(lambda: measure.main(argv), ["/embeddings", "/rerank"], True)
        self.assertEqual(off, 2, text)                                                                    # an unfiltered recall is not a measurement

    def test_register_and_the_adapter_of_qmd(self):
        class Ctx:
            def __init__(self, **settings):
                self.settings, self.tools = settings, []

            def get_config(self, name, default=None):
                return self.settings.get(name, default)

            def register_tool(self, name, **kwargs):
                self.tools.append(name)

        def plugin(**settings):
            name = "lim_graph_consent"
            for n in [n for n in sys.modules if n == name or n.startswith(name + ".")]:
                del sys.modules[n]
            spec = importlib.util.spec_from_file_location(name, PLUGIN / "__init__.py", submodule_search_locations=[str(PLUGIN)])
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            self.addCleanup(mod.embed_proxy.stop)
            ctx = Ctx(embed_proxy_port=0, qmd_cli=self.qmd, **settings)
            with mock.patch.object(mod.embed_proxy.secrets, "_ENV", {}):
                mod.register(ctx)
            self.assertEqual(len(ctx.tools), 6)
            running = mod.embed_proxy.running()
            mod.embed_proxy.stop()
            return running
        self.assertEqual((plugin(), plugin(cloud=False), plugin(cloud="false"), plugin(cloud=True)), (False, False, False, True))
        self.assertEqual(self.seen(), ([], False))                                                        # register itself asks nothing
        self.assertFalse(embed_proxy.start(0))                                                            # the adapter does not start by hand either
        self.assertEqual((embed_proxy.EmbedProxy(0).key_fn(), embed_proxy.EmbedProxy(0, cloud=True).key_fn()), ("", VALUE))


if __name__ == "__main__":
    unittest.main()
