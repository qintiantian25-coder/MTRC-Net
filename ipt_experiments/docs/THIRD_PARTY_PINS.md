# Third-party source pins

The repository records these upstream sources as Git submodules and pins them
by the following gitlink commit IDs. Keep the upstream license and provenance
files intact.

| Directory | Source | Commit |
|---|---|---|
| `third_party/bpcnet` | https://github.com/Richard-153/Wave.git | `c8100c8492031a9e1619afc93d8e87a7b9e5e7c9` |
| `third_party/wbtsn` | https://github.com/Richard-153/WBTSN.git | `492b2c2d4d526404fc005d189c2d1530312b91f4` |
| `third_party/basicsr` | https://github.com/XPixelGroup/BasicSR.git | `8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a` |
| `third_party/basicvsrpp` | https://github.com/ckkelvinchan/BasicVSR_PlusPlus.git | `bbd417c6ac3b995148e98960f4b7458900774889` |

Verify after checkout with:

```bash
git submodule status
```
