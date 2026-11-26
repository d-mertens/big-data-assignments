set -euo pipefail

# Delete the entire Assignment 4 Azure Resource Group

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RG_NAME="${RG_NAME:-rg-bigdata-a4}"

echo "================================================================="
echo " Assignment 4 Azure Teardown"
echo "================================================================="
echo "[*] Deleting resource group '${RG_NAME}' (all VMs, disks, IPs, VNet)..."

if az group exists --name "${RG_NAME}" | grep -qi true; then
    az group delete --name "${RG_NAME}" --yes
    rm -f "${SCRIPT_DIR}/cluster_env.sh" "${SCRIPT_DIR}/hostfile"
    echo "[✓] Resource group '${RG_NAME}' completely deleted. Zero lingering charges."
else
    echo "[*] Resource group '${RG_NAME}' does not exist."
fi
