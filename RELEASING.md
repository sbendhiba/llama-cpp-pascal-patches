# Rebasing onto a new llama.cpp

The patch set is generated against one specific llama.cpp tag, recorded in
[README.md](README.md). Upstream moves daily; the patches only apply at zero fuzz and zero offset on
that tag. This is the procedure for moving them, and the failure modes that make it more than a
mechanical re-apply.

## Where the work lives

**A llama.cpp release goes on `main`. A pre-release build gets its own branch.** So `main` is the set
against `v1.1.1`, `v1.1.0`/`v1.0.0`/`v0.9.0`/`v0.8.0`/… are the release tags behind it, and `b12211`/`b11539`/`b11601`
are branches because llama.cpp never called those builds a release - they are build numbers someone
needed a working set against between tags. Cut the branch the day the tag is not out yet; fold it into
`main` when llama.cpp ships the version it was aiming at, and leave the branch alone afterwards because
its tag still points at the work as measured.

Two consequences worth acting on rather than discovering later. A branch and a tag must not both carry
the same name for long: `refs/heads/v1.0.0` alongside `refs/tags/v1.0.0` makes `git rev-parse v1.0.0`
ambiguous (this repo warns about it on every such ref) and the branch is redundant the moment `main`
takes the release. And when `main` moves past a release tag with anything - even prose - the tag is
behind the branch it names, so say which of the two is authoritative in the same commit: the tag is the
measured artifact, `main` is where the next rebase starts.

Everything below is done on a **clean tree at the new tag**, never in a working copy you also build
from. Worktrees keep it tidy:

```sh
git -C llama.cpp worktree add ../rebase v0.7.0      # pristine tree at the new tag
```

## 1. Find out what actually broke

Apply the current set in numeric order and collect every failure:

```sh
cd ../rebase
for p in ../llama-cpp-pascal-patches/patches/*.patch; do
  b=$(basename "$p")
  patch -p1 -F0 --batch --no-backup-if-mismatch < "$p" >/dev/null 2>&1 || echo "REJECT $b"
done
```

Two things this list gets wrong, both of which cost real time if you believe it:

- **Cascade failures.** A patch whose prerequisite was skipped also rejects. On the `v0.5.0` to
  `v0.6.0` rebase 16 patches rejected and 3 of them (24, 25, 27) were pure cascades: they applied
  with no changes at all once their prerequisite was ported.
- **Patches that "applied" but shouldn't be trusted.** Anything reporting an offset needs
  regenerating too, because the whole zero-offset contract is what makes the next rebase diagnosable.

So treat this as a work queue, not a verdict. Work it **in application order**: later patches read
lines earlier ones wrote, and a fix late in the sequence can invalidate an earlier one.

## 2. For each failure, decide which of three it is

**Fixed upstream — delete it.** Upstream implemented the same thing, or made it unnecessary. Delete
the `.patch`, remove its row from the README table and its entry from `docs/patches.md`, and write
down what replaced it, with the upstream commit or PR number. This repo has shrunk four times on
this rule: 43 went at `v0.5.0` (upstream added `DSV4_HC_PRE`/`DSV4_HC_POST`), 44 went at `v0.6.0`
(upstream added the indexer key pool), 48 lost most of its reason to exist at `v0.6.0`
(upstream fuses one `RMS_NORM`->`SCALE` pair itself), 34/39/46 went at `b11539` (upstream's
`llama_moe_cache`, GDN lanes-per-column), and 08 went at `v0.7.0` (upstream gives `sm_60` the whole
MMVQ `MUL_MAT_ID` ceiling it existed to raise). Carrying a patch upstream already provides is
not conservative - it allocates a second copy of a feature and can silently fight the real one.

**Moved — port it and regenerate.** The intent is still needed, the code around it shifted.

**Replaced — usually drop it.** Sometimes the surface the patch hooked into no longer exists, and
porting it is a redesign plus a fresh measurement, not a rebase. That is how 45 went at `v0.6.0`:
`set_input_qsa` became `set_input_kpool`, its tensors were replaced, and the scoring it fed moved
into a fused node. Say so explicitly in the docs, and say what remains unmeasured.

Before you port anything, check whether upstream **retuned a constant** your patch overrides.
Several patches here exist only because of a value upstream tuned for other hardware. If it applies
and the value is now the same, it does nothing. If the value changed for the better, delete the
patch and note why.

Worse, and this is the case `v0.7.0` caught: the patch can edit a value the caller **no longer
reaches**. Upstream put an early `return` for `cc == GGML_CUDA_CC_PASCAL` above the table that
08 rewrites, on both the host dispatch and the device constexpr, so 08 applied at zero fuzz, zero
offset, with byte-exact context - and did nothing at all, because no path to it survives on this
card. All three gates pass a patch like that. The only check is to read the caller: for every value
a patch sets, find the branch that decides whether the card takes it, and confirm that branch still
leads to the patched code. Note that a patch like this can sit in a published branch for a whole ref
before anything notices - `1623d8ce4` is an ancestor of `b11601`, so 08 was already dead there.

## 3. Regenerate every patch at exact context

A patch whose context shifted must be re-cut, or the next rebase cannot tell "moved" from "broken":

```sh
base=$(git rev-parse HEAD)                 # tree state below this patch
<apply or hand-port the patch>
git add -A && git commit -m "rebase: <name>"
git diff "$base" HEAD > patches/<name>     # exact context, by construction
```

Keep one commit per patch. If you fix a placement mistake after the fact, fold it into that patch's
own diff (`git diff <base> HEAD -- <the files that patch owns>`) rather than letting the correction
live only in a later commit - the file on disk and the patch that produces it must not diverge.

Folding a change into a patch in the middle of the set means resetting to that patch's **parent** and
re-running the loop from there, so the patches after it get rebuilt too. `git reset --hard <sha>^^` is a
grandparent, not a parent: doing that for patch 49 dropped patch 47's commit, and the only reason it was
caught is that gate 2 then reported a diff in `ggml-backend.cpp` - a file the fold never touched. A
mystery file in the identity gate is a history error, not a patch error.

Two ways to get that fold wrong, both seen on the `v0.8.0` port:

- **Fold at the patch, not at the tip.** `git diff <patch>^ HEAD -- <files>` while HEAD is the last
  patch of the set sweeps every later patch that touched those files into the old one. The result
  applies, compiles and is wrong: patch 19 came back 312 lines longer than it should be and the next
  patch then landed at a 312-line offset, which gate 1 caught. Use a throwaway worktree at that
  patch's commit, add the fix there, and diff its parent against it.
- **Port in numeric order, hand-ports included.** A regenerated patch records the context of the
  tree it was cut on. Cut 19 before 18 existed and 18's own diff then expects 19's helper block to be
  present, so 18 no longer applies at its position even though both patches are fine. Apply, commit
  and regenerate strictly in file-number order; if a patch cannot be cut yet, park it (`pending.txt`)
  and come back.

And three ways to get the *regeneration* wrong, all of them from the `v1.0.0` port, all of them silent:

- **`git commit -am` does not stage new files.** Ten patches in this set create sources (12, 52, 63,
  64, 65, 67, 71, 78, 90, 91). With `-a` their new files stayed untracked, so the commit was missing
  them and the regenerated diff - cut from that commit - was missing them too, and the set still
  applied because the hunks that create a file are only as good as the commit they were cut from.
  Use `git add -A` and then commit.
- **Never overwrite a derived artifact without checking it is not empty.** A mangled `git` invocation in
  the regeneration loop produced zero commits and the loop wrote five empty diffs over five real patch
  files without complaining. Recoverable here only because the patch files were committed one ref
  back. The guard is one line: `if [ ! -s /tmp/recut.patch ]; then die; fi`.
- **`PINNED_COMMIT` is the commit the tag peels to, not the tag object sha.** For an annotated tag
  `git rev-parse v1.0.0` returns the tag object (`a6d1a74db`), and `git clone --branch v1.0.0` checks
  out the commit (`b1b770d`). The ref check in `scripts/patch-llama.sh` is what made this visible: it
  refused the apply and named both shas. Ask for `v1.0.0^{commit}` when you read the value off a tag.

## 4. Gates to run before touching a card

**Clean-room apply.** Fresh tree at the new tag, apply every regenerated patch, and require no
`FAILED` and no `offset` anywhere.

**Tree identity.** The tree produced by the clean-room apply must be **byte-identical** to the tree
you reviewed patch by patch. This is what proves the patch files contain exactly what you examined,
and nothing accumulated in between.

**Host-side syntax check.** Compile every non-CUDA translation unit the set touches:

```sh
g++ -fsyntax-only -std=c++17 -D_GNU_SOURCE \
  -Icommon -Iinclude -Iggml/include -Iggml/src -Iggml/src/ggml-cpu -Isrc \
  common/sampling.cpp ggml/src/ggml-backend.cpp src/llama.cpp src/llama-context.cpp \
  src/llama-model.cpp src/llama-sampler.cpp src/models/qwen4exp.cpp tests/test-backend-ops.cpp
```

Add `-I<build>/src` for `src/llama.cpp`: it includes the generated `llama-version.h`, which exists only
under the build directory. Without it that one file fails for a reason that has nothing to do with the
patches, and the easy wrong conclusion is that the set is broken.

Do not skip this because "the patches applied". A hunk that matches identical context in two places
lands in the first one, and `-F0` is perfectly content with that: on `v0.6.0` a `models.h` edit
intended for `llama_model_qwen4exp::graph` landed in `llama_model_qwen35::graph`, which upstream had
grown in the meantime. Only the compiler noticed. Same class of problem: a patch that adds a
parameter to a function gains **new callers** upstream - `graph_mtp` was added to qwen4exp in the
same window and had to be updated by hand, and a helper that only one graph constructor called went
uncalled by the second one.

**Identifier sweep.** Grep the patches for every `llama_*` / `ggml_*` / `GGML_*` name they use and
confirm each still resolves in the patched tree. Renames produce exactly this failure: applies
cleanly, references something that no longer exists. Two ways to get this gate wrong, both met on the
`v0.9.0` port:

- **`git grep` cannot see the tree a clean-room apply produces.** The files a patch *creates* are
  untracked there, so every kernel and env switch the P60 block adds reads as a missing identifier -
  20 phantom misses, then 394 of them once the pattern was also wrong. Grep the directory (`grep -r`),
  not the index.
- **GNU `grep -E` has no `(?:…)` groups.** `\b(?:llama|ggml)_[a-z0-9_]+\b` under `-E` is not what it
  looks like: `(` is a literal and `?` quantifies it, so the alternation quietly degrades and the
  `llama_*` half matches nothing. Plain `(...)` groups, or `-P`.
- One legitimate miss is expected in a set this size: a patch that introduces a switch and a later
  patch that deletes the code using it. `GGML_CUDA_P60_MEGA_GRAPHS` is introduced by 85 and removed by
  86, so it resolves nowhere while both are applied. Read the sweep's output, do not just require zero.

**Deleting a patch can break a later one that borrowed from it.** At `b12211`, 32 was deleted as
replaced by upstream - and 33 called `sched_backend_is_cpu`, which 32 defined. The apply gates said
nothing (33's own hunks landed), and the host syntax check failed with an undeclared identifier.
When a patch goes, grep the rest of the set for the symbols it defined and move them into whoever
still uses them; the identifier sweep only checks that a name exists *somewhere*, and a name that
exists in a deleted patch's diff is not in the tree.

**A callee can change its output contract, not just its signature.** Patch 71 at `b12211` applied
at zero fuzz and zero offset - every context line around the call was ours - and then failed to
compile, because upstream's `mm_ids_helper` had swapped a `bounds` array for a `tile_spec` list and
added a parameter. The signature was the visible half; the invisible half was that 71's own kernel
read the array that no longer gets produced. When a port touches a call into upstream code, read
what the callee *writes*, not only what it takes.

**The build is a gate, not a formality.** A patch can apply at zero fuzz and zero offset, with
byte-exact context, and still be wrong in a way only nvcc sees, because the *thing it calls* changed
shape. Patch 31 launches `flash_attn` and v0.9.0 gave that kernel a `kv_rows` parameter: the chunk
path's launch kept the v0.8.0 argument list, so the call bound one argument short and every template
instantiation of `launch_fattn` failed - in `fattn-mma-f16.cuh` and `fattn.cu`, three files away from
the line the patch touched. Gates 1-3 pass it; only the compile catches it, and only if the build is
run *before* the cards.

Then, on the hardware: `test-backend-ops` and `llama-bench` with both arms per
[benchmarks/README.md](benchmarks/README.md).

**Reproducibility is decided on the logits, not on the text.** Run `benchmarks/det-logits.sh` against the new build before publishing. Greedy text is a bad instrument: a run that is not repeating itself can still print the same sentence, and the probe originally written here hashed `llama-cli` stdout, which contains the timing block - so it reported three different digests for three runs of the *reference* arm and told you nothing. Two batch shapes matter and they exercise different patches: a 512-token chunk (prefill halves) and a run of 4-token chunks (the 2-6-token verify path). This is how patch 24 was found and retired to opt-in on the `v0.9.0` set: every throughput and correctness gate it had passed for two releases, and its logits were not stable.

**`test-backend-ops` has to be driven one op at a time.** At `v0.9.0` stock aborts on a Pascal card
partway through `MUL_MAT` (`type_a=q4_K, m=8192, n=9, k=512, per=[0,1,2,3]` reaches
`GGML_ASSERT(convert_func != nullptr)` in `ggml-cuda.cu`) - the same case, at its own line 1516, in
stock `v0.8.0`. A single-suite run therefore ends there and tells you nothing about the 129 ops after
it. Run `-b CUDA0 -o <OP>` per op from `--list-ops`, both arms, and compare the per-op
pass/fail/crash counts: an abort becomes a row instead of an ending. The stock arm is not optional -
without it, an upstream gap on the card looks exactly like a port defect.

One op is still not small enough, and the v1.0.0 run showed how that looks: with `-j 8` the two arms of
`MUL_MAT` logged 1347 and 1027 lines and both were "OK" up to the point where they were not comparable -
the upstream abort ends whichever worker hits it, so the surviving coverage depends on thread schedule
rather than on the build. Split by weight type (`-o MUL_MAT -p "type_a=q4_K,"`, one run per type, `-j 1`)
and the counts line up exactly: 16 types on both `MUL_MAT` and `MUL_MAT_ID`, every one identical between
arms. A count difference between arms is only evidence of a difference in builds if the case sets are
provably the same.

## Dropping a single patch

Dropping one from the middle generally means rebasing the rest, so find the real dependency set
instead of guessing: start from the working prefix and remove patches one at a time, keeping only
removals after which the target still applies at zero fuzz and zero offset. For `12-mmvq-f16-sm60`
on `v0.6.0` that came out as 02, 07, 08, 09, 10 - and 01, 04, 05, 11 were genuinely unnecessary,
which no one could have guessed from the file list.

Expect the dropped set to apply at small offsets: those are line-number shifts with exact context,
not fuzz, and they are safe - but say so, because the zero-offset claim in the README is written for
the complete set.

## Also update

- **re-point this repo's own tag at `main`** — `git tag -f v0.6.0 main && git push -f origin refs/tags/v0.6.0`.
  That tag is what the README's apply block checks out, so anything committed after it is invisible to
  anyone following those instructions. On 2026-10-11 it was stale twice over: first by a patch set
  whose count the README had already changed, then by a default value. It is a published ref, so
  moving it is a force-push and the one action here that needs a human to decide the moment is right
- the tag in `README.md`, in `docs/patches.md`'s header, and in `benchmarks/results/` file names
- **this repo's own branch and tag share a name** (`b12211`, and now `v1.0.0`): one is `refs/heads/...`,
  the other `refs/tags/...`, and they are meant to point at the same commit. If you commit anything after
  cutting the tag, the tag is behind the branch and the README's apply instructions describe code nobody
  tagged. `git rev-parse v1.0.0` in this repo resolves to whichever of the two git prefers, so when it
  matters say `refs/tags/v1.0.0` or `v1.0.0^{commit}`
- patch counts, **recomputed** from the table rather than edited by hand: the scope counts, the
  off-by-default counts, and the "N of the M are off by default" sentences are all wrong the moment a
  patch is deleted
- every cross-reference to a deleted patch (search for its number - other patches' entries cite it
  as justification, and those justifications are now stale)
- `docs/patches.md`: add a dated deletion note next to the existing ones, saying which upstream
  change made it redundant
