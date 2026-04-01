terraform {
  required_version = ">= 1.5.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.90"
    }
  }

  # Store state in Azure Blob Storage (recommended for teams)
  # backend "azurerm" {
  #   resource_group_name  = "tfstate-rg"
  #   storage_account_name = "tfstatesa"
  #   container_name       = "tfstate"
  #   key                  = "flight-mlops.tfstate"
  # }
}

provider "azurerm" {
  features {
    key_vault {
      purge_soft_delete_on_destroy = true
    }
  }
}

data "azurerm_client_config" "current" {}

# ── VARIABLES ────────────────────────────────────────────────
variable "location" {
  default = "australiaeast"
}
variable "prefix" {
  default = "flightmlops"
}
variable "environment" {
  default = "prod"
}

# ── RESOURCE GROUP ───────────────────────────────────────────
resource "azurerm_resource_group" "rg" {
  name     = "${var.prefix}-rg"
  location = var.location
  tags = {
    project     = "flight-price-mlops"
    environment = var.environment
    owner       = "kwabena-sarpong"
  }
}

# ── STORAGE ACCOUNT ──────────────────────────────────────────
resource "azurerm_storage_account" "sa" {
  name                     = "${var.prefix}sa"
  resource_group_name      = azurerm_resource_group.rg.name
  location                 = azurerm_resource_group.rg.location
  account_tier             = "Standard"
  account_replication_type = "LRS"
  min_tls_version          = "TLS1_2"
  tags                     = azurerm_resource_group.rg.tags
}

# ── KEY VAULT ────────────────────────────────────────────────
resource "azurerm_key_vault" "kv" {
  name                = "${var.prefix}-kv"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  tenant_id           = data.azurerm_client_config.current.tenant_id
  sku_name            = "standard"

  access_policy {
    tenant_id = data.azurerm_client_config.current.tenant_id
    object_id = data.azurerm_client_config.current.object_id

    secret_permissions = [
      "Get", "List", "Set", "Delete", "Purge"
    ]
  }
  tags = azurerm_resource_group.rg.tags
}

# ── APPLICATION INSIGHTS ─────────────────────────────────────
resource "azurerm_application_insights" "ai" {
  name                = "${var.prefix}-ai"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  application_type    = "web"
  tags                = azurerm_resource_group.rg.tags
}

# ── AZURE ML WORKSPACE ───────────────────────────────────────
resource "azurerm_machine_learning_workspace" "ml" {
  name                    = "${var.prefix}-ws"
  location                = azurerm_resource_group.rg.location
  resource_group_name     = azurerm_resource_group.rg.name
  application_insights_id = azurerm_application_insights.ai.id
  key_vault_id            = azurerm_key_vault.kv.id
  storage_account_id      = azurerm_storage_account.sa.id

  identity {
    type = "SystemAssigned"
  }
  tags = azurerm_resource_group.rg.tags
}

# ── CONTAINER REGISTRY ───────────────────────────────────────
resource "azurerm_container_registry" "acr" {
  name                = "${var.prefix}acr"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "Standard"
  admin_enabled       = true
  tags                = azurerm_resource_group.rg.tags
}

# ── AKS CLUSTER ──────────────────────────────────────────────
resource "azurerm_kubernetes_cluster" "aks" {
  name                = "${var.prefix}-aks"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  dns_prefix          = "${var.prefix}-aks"
  kubernetes_version  = "1.28"

  default_node_pool {
    name                = "default"
    node_count          = 2
    vm_size             = "Standard_D2_v2"
    enable_auto_scaling = true
    min_count           = 1
    max_count           = 4
  }

  identity {
    type = "SystemAssigned"
  }

  network_profile {
    network_plugin    = "azure"
    load_balancer_sku = "standard"
  }

  tags = azurerm_resource_group.rg.tags
}

# Grant AKS access to pull from ACR
resource "azurerm_role_assignment" "aks_acr" {
  principal_id                     = azurerm_kubernetes_cluster.aks.kubelet_identity[0].object_id
  role_definition_name             = "AcrPull"
  scope                            = azurerm_container_registry.acr.id
  skip_service_principal_aad_check = true
}

# ── OUTPUTS ──────────────────────────────────────────────────
output "resource_group_name" {
  value = azurerm_resource_group.rg.name
}
output "ml_workspace_name" {
  value = azurerm_machine_learning_workspace.ml.name
}
output "acr_login_server" {
  value = azurerm_container_registry.acr.login_server
}
output "acr_name" {
  value = azurerm_container_registry.acr.name
}
output "aks_name" {
  value = azurerm_kubernetes_cluster.aks.name
}
output "aks_kube_config" {
  value     = azurerm_kubernetes_cluster.aks.kube_config_raw
  sensitive = true
}
output "appinsights_connection_string" {
  value     = azurerm_application_insights.ai.connection_string
  sensitive = true
}
