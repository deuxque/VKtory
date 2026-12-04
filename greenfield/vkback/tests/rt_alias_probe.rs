//! On-card GPU test for Stage 2A: verifies `VK_IMAGE_CREATE_ALIAS_BIT` does not change
//! `vkGetImageMemoryRequirements` (size, alignment, or memory_type_bits) on RADV for common
//! `OPTIMAL` color RT / UAV formats.

use ash::vk;

#[test]
fn alias_bit_preserves_radv_optimal_color_memory_requirements() {
    unsafe {
        let entry = match ash::Entry::load() {
            Ok(e) => e,
            Err(e) => {
                eprintln!("no Vulkan loader: {e}");
                return;
            }
        };
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = match entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("no instance: {e}");
                return;
            }
        };
        let Some(phys) = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU)
        else {
            eprintln!("no discrete GPU");
            instance.destroy_instance(None);
            return;
        };
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
        instance.get_physical_device_properties2(phys, &mut p2);

        let q = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
        let dev = instance
            .create_device(phys, &vk::DeviceCreateInfo::default().queue_create_infos(&q), None)
            .expect("create_device");

        let formats = [
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::B10G11R11_UFLOAT_PACK32,
            vk::Format::R32_SFLOAT,
            vk::Format::R16G16_SFLOAT,
        ];
        let usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::COLOR_ATTACHMENT;

        for fmt in formats {
            let base_ci = vk::ImageCreateInfo::default()
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                .image_type(vk::ImageType::TYPE_2D)
                .format(fmt)
                .extent(vk::Extent3D { width: 1920, height: 1080, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let alias_ci = base_ci.flags(vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::ALIAS);

            let img_plain = dev.create_image(&base_ci, None).expect("plain image");
            let img_alias = dev.create_image(&alias_ci, None).expect("alias image");
            let req_plain = dev.get_image_memory_requirements(img_plain);
            let req_alias = dev.get_image_memory_requirements(img_alias);
            dev.destroy_image(img_plain, None);
            dev.destroy_image(img_alias, None);

            if drv.driver_id == vk::DriverId::MESA_RADV {
                assert_eq!(req_alias.size, req_plain.size, "{fmt:?}: ALIAS changed size");
                assert_eq!(req_alias.alignment, req_plain.alignment, "{fmt:?}: ALIAS changed alignment");
                assert_eq!(req_alias.memory_type_bits, req_plain.memory_type_bits, "{fmt:?}: ALIAS changed memory_type_bits");
            }
        }

        dev.destroy_device(None);
        instance.destroy_instance(None);
    }
}
