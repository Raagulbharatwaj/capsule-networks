import torch
import torch.nn as nn
import torch.nn.functional as F

def squash(x, dim=-1):
    """Non-linear activation function for capsules."""
    norm = torch.norm(x, p=2, dim=dim, keepdim=True)
    scale = norm**2 / (1 + norm**2) / (norm + 1e-8)
    return scale * x

class PrimaryCaps(nn.Module):
    """Primary Capsule Layer."""
    def __init__(self, in_channels, out_channels, capsule_dim, kernel_size, stride):
        super(PrimaryCaps, self).__init__()
        self.capsule_dim = capsule_dim
        self.conv = nn.Conv2d(in_channels, out_channels * capsule_dim, 
                              kernel_size=kernel_size, stride=stride)

    def forward(self, x):
        outputs = self.conv(x)
        # Reshape to (batch_size, num_capsules, capsule_dim)
        batch_size = outputs.size(0)
        outputs = outputs.view(batch_size, -1, self.capsule_dim)
        return squash(outputs)

class DigitCaps(nn.Module):
    """Digit Capsule Layer with Dynamic Routing."""
    def __init__(self, in_num_caps, in_dim, out_num_caps, out_dim, routing_iters=3):
        super(DigitCaps, self).__init__()
        self.in_num_caps = in_num_caps
        self.in_dim = in_dim
        self.out_num_caps = out_num_caps
        self.out_dim = out_dim
        self.routing_iters = routing_iters

        # Weight matrix W: (out_num_caps, in_num_caps, out_dim, in_dim)
        self.W = nn.Parameter(torch.randn(out_num_caps, in_num_caps, out_dim, in_dim) * 0.01)

    def forward(self, x):
        # x: (batch_size, in_num_caps, in_dim)
        batch_size = x.size(0)
        
        # Reshape x for matrix multiplication: (batch_size, 1, in_num_caps, in_dim, 1)
        x_reshaped = x.unsqueeze(1).unsqueeze(4)
        
        # Prediction vectors u_hat: (batch_size, out_num_caps, in_num_caps, out_dim, 1)
        # W: (out_num_caps, in_num_caps, out_dim, in_dim)
        u_hat = torch.matmul(self.W, x_reshaped)
        u_hat = u_hat.squeeze(-1) # (batch_size, out_num_caps, in_num_caps, out_dim)

        # Dynamic Routing
        # b_ij: (batch_size, out_num_caps, in_num_caps)
        b_ij = torch.zeros(batch_size, self.out_num_caps, self.in_num_caps, device=x.device)

        for i in range(self.routing_iters):
            c_ij = F.softmax(b_ij, dim=1) # (batch_size, out_num_caps, in_num_caps)
            
            # s_j: (batch_size, out_num_caps, out_dim)
            s_j = (c_ij.unsqueeze(-1) * u_hat).sum(dim=2)
            v_j = squash(s_j, dim=-1) # (batch_size, out_num_caps, out_dim)

            if i < self.routing_iters - 1:
                # Update b_ij: (batch_size, out_num_caps, in_num_caps)
                # v_j.unsqueeze(2): (batch_size, out_num_caps, 1, out_dim)
                # u_hat: (batch_size, out_num_caps, in_num_caps, out_dim)
                agreement = (u_hat * v_j.unsqueeze(2)).sum(dim=-1)
                b_ij = b_ij + agreement

        return v_j

class Decoder(nn.Module):
    """Decoder network to reconstruct images from capsule vectors."""
    def __init__(self, input_dim, img_channels, img_size):
        super(Decoder, self).__init__()
        self.img_channels = img_channels
        self.img_size = img_size
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, img_channels * img_size * img_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (batch_size, out_dim)
        reconstructed = self.net(x)
        return reconstructed.view(-1, self.img_channels, self.img_size, self.img_size)

class CapsNet(nn.Module):
    """Full Capsule Network."""
    def __init__(self, img_size=64, img_channels=3, num_classes=2):
        super(CapsNet, self).__init__()
        self.img_size = img_size
        
        # Initial Convolution
        self.conv1 = nn.Conv2d(img_channels, 256, kernel_size=9, stride=1)
        
        # Primary Capsules
        # Output size after conv1: (64-9+1) = 56
        # PrimaryCaps with kernel 9, stride 2: (56-9)/2 + 1 = 24
        self.primary_caps = PrimaryCaps(in_channels=256, out_channels=32, 
                                        capsule_dim=8, kernel_size=9, stride=2)
        
        # Digit Capsules
        # num_primary_caps = 32 * 24 * 24 = 18432
        num_primary_caps = 32 * 24 * 24
        self.digit_caps = DigitCaps(in_num_caps=num_primary_caps, in_dim=8, 
                                    out_num_caps=num_classes, out_dim=16)
        
        # Decoder
        self.decoder = Decoder(input_dim=16, img_channels=img_channels, img_size=img_size)

    def forward(self, x, y=None):
        x = F.relu(self.conv1(x))
        x = self.primary_caps(x)
        v_j = self.digit_caps(x) # (batch_size, num_classes, 16)
        
        # Length of capsules represents probability
        probs = torch.norm(v_j, dim=-1)
        
        if y is None:
            # During inference, use the capsule with max length
            _, max_idx = probs.max(dim=1)
            y = max_idx
            
        # Masking: only keep the vector of the correct class
        # y is (batch_size,)
        batch_size = v_j.size(0)
        masked_v_j = v_j[torch.arange(batch_size), y] # (batch_size, 16)
        
        reconstruction = self.decoder(masked_v_j)
        
        return probs, reconstruction

class CapsNetLoss(nn.Module):
    """Combined Margin Loss and Reconstruction Loss."""
    def __init__(self, reconstruction_weight=0.0005):
        super(CapsNetLoss, self).__init__()
        self.reconstruction_weight = reconstruction_weight

    def forward(self, images, labels, probs, reconstructions):
        # Margin Loss
        # labels: (batch_size,) -> one_hot: (batch_size, num_classes)
        num_classes = probs.size(1)
        labels_one_hot = F.one_hot(labels, num_classes).float()
        
        left = F.relu(0.9 - probs)**2
        right = F.relu(probs - 0.1)**2
        
        margin_loss = labels_one_hot * left + 0.5 * (1.0 - labels_one_hot) * right
        margin_loss = margin_loss.sum(dim=1).mean()
        
        # Reconstruction Loss (MSE)
        reconstruction_loss = F.mse_loss(reconstructions, images)
        
        total_loss = margin_loss + self.reconstruction_weight * reconstruction_loss
        return total_loss, margin_loss, reconstruction_loss
