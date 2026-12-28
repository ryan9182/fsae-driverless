import torch
import torch.nn as nn
import pillars


# Neural network architecture
class PointPillars(nn.Module):
    def __init__(self):
        super().__init__()

        # Since our problem is spatial, we need to upscale the feature map so that the network can retain spatial context. This does that
        # by blending together nearby cells (no learned weights) to produce a smooth, larger feature map
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        # read the point pillars paper. This is a cornerstone of the network. It takes the points in the pillars and passes them through to a
        # feature network. It is esentially the mechanism collapsing the 3D problem to a 2D one
        self.mini_point_net = nn.Sequential(
            nn.Conv2d(pillars.NUM_CHANNELS, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # The following are simple convolutions of various types. I encourage you to research each
        self.stage1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        self.stage2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        # seperated into depthwise and pointwise
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, groups=128),
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
        )

        self.stage4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, groups=128),
            nn.Conv2d(128, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(),
        )

        # These are dialated depthwise seperated convolutions. Due to the limitations of lidar, our model
        # must learn to chain together cones starting from the more reliable cones infront of the car.
        # These convolutions expand the networks global vision and allow it to "chain together" cones for color purposes
        self.context = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=2, dilation=2, groups=256),
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=4, dilation=4, groups=256),
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        # These pair with the upsample stage to allow the model to learn how to preserve information
        # through upsampling while still giving us a smooth feature map that transposed convs often don't
        self.upblend1 = nn.Sequential(
            nn.Conv2d(384, 384, kernel_size=3, padding=1, groups=384),
            nn.Conv2d(384, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
        )

        self.upblend2 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, groups=256),
            nn.Conv2d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(),
        )

        # our network uses a two head architecture. This one decies if a cone is presnet and its type
        # by using a heatmap. It uses logits to represent the percentage of a cone being there
        self.classification_head = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=128),
            nn.Conv2d(128, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 4, kernel_size=1)
        )

        # This one decides a cones offset from the pillar center (read the paper)
        self.location_head = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, groups=128),
            nn.Conv2d(128, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 2, kernel_size=1)
        )

    # The forward pass of our model. Basically push the data through the above architecture in a certain way
    # I'm not gonna explain what everything does because that would be paragraphs but you should look it up
    def forward(self, x):
        x = self.mini_point_net(x)
        x = torch.max(x, dim=3, keepdim=True).values
        x = x.reshape(
            x.shape[0], x.shape[1],
            pillars.num_cells_x,
            pillars.num_cells_y,
        )
        st1 = self.stage1(x)
        st2 = self.stage2(st1)
        st3 = self.stage3(st2)
        st4 = self.stage4(st3)
        st4 = st4 + self.context(st4)
        x = self.upsample(st4)
        x = torch.cat([x, st3], dim=1)
        x = self.upblend1(x)
        x = self.upsample(x)
        x = torch.cat([x, st1], dim=1)
        x = self.upblend2(x)
        classification = self.classification_head(x)
        location = self.location_head(x)

        return classification, location
