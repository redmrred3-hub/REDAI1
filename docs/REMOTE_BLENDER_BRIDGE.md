# Remote Blender 5.1 bridge (Kaggle ↔ Windows)

RED AI can now transfer a generated GLB and its PBR maps to Blender over the existing TCP bridge, then retrieve Blender's textured GLB. For a Kaggle runtime, connect the two machines over a private Tailscale network. Do **not** expose port 9876 to the public internet or use router port-forwarding.

## 1. Windows PC: start Blender's private bridge

1. Install and sign in to Tailscale on the Windows PC.
2. Pull the latest REDAI1 `main` branch.
3. Open PowerShell in the repository folder.
4. Run:

```powershell
.\scripts\start_blender_bridge.ps1
```

If Blender is not found automatically, pass its executable:

```powershell
.\scripts\start_blender_bridge.ps1 -BlenderExe "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
```

The launcher binds only to the PC's Tailscale IPv4 address, creates a new random shared token, and prints three values:
- `RED_AI_BLENDER_HOST`
- `RED_AI_BLENDER_PORT`
- `RED_AI_BLENDER_TOKEN`

Keep the token private. It is also stored in the ignored local file `.redai-blender-token`. Leave this PowerShell/Blender process running while RED AI uses Blender.

## 2. Kaggle: join the same private tailnet

Create a Tailscale **ephemeral auth key** in the Tailscale admin console. Store it in Kaggle Notebook Secrets as `TAILSCALE_AUTHKEY`; do not paste it into a notebook cell or commit it to GitHub.

In a Kaggle cell, start Tailscale userspace networking:

```bash
!curl -fsSL https://tailscale.com/install.sh | sh
!tailscaled --tun=userspace-networking --socks5-server=127.0.0.1:1055 --state=/tmp/redai-tailscale.state --socket=/tmp/redai-tailscale.sock &
!sleep 2
!tailscale --socket=/tmp/redai-tailscale.sock up --authkey="$TAILSCALE_AUTHKEY" --hostname=redai-kaggle --accept-routes
```

If the Kaggle environment does not expose the secret as an environment variable automatically, retrieve it from Kaggle Secrets using the notebook's supported secret interface and set `TAILSCALE_AUTHKEY` in the current kernel environment. Never print the key.

## 3. Configure RED AI in the Kaggle kernel

Use the three values printed by the Windows launcher. Set them in the current Kaggle session (not in tracked YAML):

```python
import os
os.environ["RED_AI_BLENDER_HOST"] = "100.x.y.z"  # Windows PC's Tailscale IPv4
os.environ["RED_AI_BLENDER_PORT"] = "9876"
os.environ["RED_AI_BLENDER_TOKEN"] = "paste-the-local-token-here"
os.environ["RED_AI_BLENDER_SOCKS5"] = "127.0.0.1:1055"
```

Then pull the current repository and launch RED AI. The controller reads these environment overrides when it is created. If the app/core was already initialized, restart the Studio process after setting them.

## 4. What the bridge transfers

- Generated mesh file to the Windows Blender process.
- PBR albedo, roughness, metallic, normal and AO maps.
- UV unwrap and material-node operations.
- Textured GLB back to the Kaggle output folder.

The bridge has bounded payload limits (42 MiB mesh/export, 32 MiB total PBR maps; 12 MiB per map). Larger assets must be reduced or transferred through a separate file-sharing workflow. Blender remains running on the Windows PC; the Kaggle GPU still performs Hunyuan3D generation.

## Security and troubleshooting

- The bridge refuses non-loopback binds without `RED_AI_BLENDER_TOKEN`.
- Bind only to a private VPN address. Never bind the bridge to `0.0.0.0` on a public network.
- Do not share the token, auth key, or `.redai-blender-token` file.
- Confirm both devices appear online in the same Tailscale network and that its access policy permits TCP port 9876 from the Kaggle device to the Windows device.
- If the bridge is unreachable, confirm the Windows Blender process is still running and re-check the Tailscale IP.
- To rotate the bridge secret, stop the Blender process and run the PowerShell launcher again; it creates a fresh token.
