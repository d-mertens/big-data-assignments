#!/usr/bin/env bash
set -euo pipefail

# Provision 3 homogeneous Azure Ubuntu 24.04 VMs (Standard_B2s_v2) in spaincentral
# for multi-node OpenMPI Assignment 4 benchmarks.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A4_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
KEY_DIR="${SCRIPT_DIR}/.keys"
KEY_PATH="${KEY_DIR}/id_ed25519"

RG_NAME="${RG_NAME:-rg-bigdata-a4}"
LOCATION="${LOCATION:-spaincentral}"
VM_SIZE="${VM_SIZE:-Standard_B2s_v2}"
NODE_COUNT="${NODE_COUNT:-3}"
ADMIN_USER="${ADMIN_USER:-azureuser}"
IMAGE="${IMAGE:-Ubuntu2404}"

echo "================================================================="
echo " Assignment 4 Azure Multi-Node Provisioner"
echo "================================================================="
echo " Resource Group : ${RG_NAME}"
echo " Location       : ${LOCATION}"
echo " VM Size        : ${VM_SIZE} (x${NODE_COUNT} nodes)"
echo " OS Image       : ${IMAGE}"
echo "================================================================="

mkdir -p "${KEY_DIR}"
if [ ! -f "${KEY_PATH}" ]; then
    echo "[*] Generating temporary Ed25519 SSH key..."
    ssh-keygen -t ed25519 -N "" -f "${KEY_PATH}" -C "bigdata-a4-cluster" >/dev/null
    chmod 600 "${KEY_PATH}"
fi

echo "[1/6] Creating Resource Group and Virtual Network..."
az group create --name "${RG_NAME}" --location "${LOCATION}" --output none
az network vnet create \
    --resource-group "${RG_NAME}" \
    --name vnet-a4 \
    --address-prefix 10.42.0.0/16 \
    --subnet-name subnet-a4 \
    --subnet-prefix 10.42.1.0/24 \
    --output none

az network nsg create --resource-group "${RG_NAME}" --name nsg-a4 --output none
az network nsg rule create \
    --resource-group "${RG_NAME}" --nsg-name nsg-a4 --name AllowSSH \
    --priority 1000 --access Allow --protocol Tcp --direction Inbound \
    --source-address-prefixes '*' --destination-port-ranges 22 --output none
az network nsg rule create \
    --resource-group "${RG_NAME}" --nsg-name nsg-a4 --name AllowVNetMPI \
    --priority 1010 --access Allow --protocol '*' --direction Inbound \
    --source-address-prefixes VirtualNetwork --destination-address-prefixes VirtualNetwork \
    --destination-port-ranges '*' --output none

echo "[2/6] Launching ${NODE_COUNT} ${VM_SIZE} VMs in parallel..."
for i in $(seq 0 $((NODE_COUNT - 1))); do
    az vm create \
        --resource-group "${RG_NAME}" \
        --name "node${i}" \
        --image "${IMAGE}" \
        --size "${VM_SIZE}" \
        --admin-username "${ADMIN_USER}" \
        --ssh-key-values "${KEY_PATH}.pub" \
        --vnet-name vnet-a4 \
        --subnet subnet-a4 \
        --nsg nsg-a4 \
        --public-ip-sku Standard \
        --storage-sku StandardSSD_LRS \
        --no-wait \
        --output none
done

echo "[*] Waiting for all VMs to finish provisioning..."
for i in $(seq 0 $((NODE_COUNT - 1))); do
    az vm wait --resource-group "${RG_NAME}" --name "node${i}" --created
    echo "    node${i} ready."
done

echo "[3/6] Collecting node IPs and generating hostfile..."
HOSTFILE="${SCRIPT_DIR}/hostfile"
ENV_FILE="${SCRIPT_DIR}/cluster_env.sh"
: > "${HOSTFILE}"
: > "${ENV_FILE}"

PUB_IPS=()
PRIV_IPS=()
for i in $(seq 0 $((NODE_COUNT - 1))); do
    PUB_IP=$(az vm show -d -g "${RG_NAME}" -n "node${i}" --query publicIps -o tsv)
    PRIV_IP=$(az vm show -d -g "${RG_NAME}" -n "node${i}" --query privateIps -o tsv)
    PUB_IPS+=("${PUB_IP}")
    PRIV_IPS+=("${PRIV_IP}")
    echo "${PRIV_IP} slots=2" >> "${HOSTFILE}"
    echo "export NODE${i}_PUB=${PUB_IP}" >> "${ENV_FILE}"
    echo "export NODE${i}_PRIV=${PRIV_IP}" >> "${ENV_FILE}"
done
echo "export ADMIN_USER=${ADMIN_USER}" >> "${ENV_FILE}"
echo "export KEY_PATH=${KEY_PATH}" >> "${ENV_FILE}"

SSH_OPTS="-i ${KEY_PATH} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=10"

echo "[4/6] Waiting for SSH and installing GCC + OpenMPI + Python on all nodes..."
for i in $(seq 0 $((NODE_COUNT - 1))); do
    ip="${PUB_IPS[$i]}"
    until ssh ${SSH_OPTS} "${ADMIN_USER}@${ip}" "echo ok" >/dev/null 2>&1; do
        sleep 3
    done
done

for i in $(seq 0 $((NODE_COUNT - 1))); do
    ip="${PUB_IPS[$i]}"
    ssh ${SSH_OPTS} "${ADMIN_USER}@${ip}" \
        "sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential openmpi-bin libopenmpi-dev python3 >/dev/null" &
done
wait
echo "[✓] Toolchains installed on all ${NODE_COUNT} nodes."

echo "[5/6] Configuring node-to-node passwordless SSH and syncing assignment-4/..."
scp ${SSH_OPTS} "${KEY_PATH}" "${ADMIN_USER}@${PUB_IPS[0]}:~/.ssh/id_ed25519" >/dev/null
ssh ${SSH_OPTS} "${ADMIN_USER}@${PUB_IPS[0]}" "chmod 600 ~/.ssh/id_ed25519 && printf 'Host 10.42.1.*\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n' > ~/.ssh/config && chmod 600 ~/.ssh/config"

for i in $(seq 0 $((NODE_COUNT - 1))); do
    ip="${PUB_IPS[$i]}"
    ssh ${SSH_OPTS} "${ADMIN_USER}@${ip}" "mkdir -p ~/assignment-4/data/raw ~/assignment-4/data/processed"
    scp ${SSH_OPTS} -r "${A4_DIR}/src" "${A4_DIR}/scripts" "${A4_DIR}/Makefile" "${ADMIN_USER}@${ip}:~/assignment-4/" >/dev/null
    scp ${SSH_OPTS} "${HOSTFILE}" "${ADMIN_USER}@${ip}:~/assignment-4/hostfile" >/dev/null
    ssh ${SSH_OPTS} "${ADMIN_USER}@${ip}" "make -C ~/assignment-4/src clean && make -C ~/assignment-4/src all"
done

echo "[6/6] Verifying multi-node MPI communication across cluster..."
ssh ${SSH_OPTS} "${ADMIN_USER}@${PUB_IPS[0]}" \
    "mpirun --hostfile ~/assignment-4/hostfile -np $((NODE_COUNT * 2)) hostname && mpirun --hostfile ~/assignment-4/hostfile --map-by ppr:1:node -np ${NODE_COUNT} ~/assignment-4/src/verify_mpi"

echo "================================================================="
echo " [✓] Cluster Ready! Coordinator: ${ADMIN_USER}@${PUB_IPS[0]}"
echo "     Hostfile : ${HOSTFILE}"
echo "     Teardown : ${SCRIPT_DIR}/teardown_azure.sh"
echo "================================================================="
