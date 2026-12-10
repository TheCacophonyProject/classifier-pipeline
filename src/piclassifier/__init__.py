def pi_classify():
    from config.thermalconfig import ThermalConfig
    from mediumpower.wakehold import release_wake_hold
    from ml_tools.logs import fix_std_streams_after_fork

    # medium power and the classifier both fork while other threads may be logging
    fix_std_streams_after_fork()

    thermal_config = ThermalConfig.load_from_file()
    parse_file = None
    if (
        thermal_config.recorder.use_low_power_mode
        and thermal_config.recorder.instant_classify
        and thermal_config.recorder.rec_window.inside_window()
    ):
        from mediumpower.mediumpower import main

        try:
            parse_file, restart_pending = main(thermal_config)
        finally:
            release_wake_hold("left medium power")
        if not parse_file and restart_pending:
            return
    else:
        # The hold only checks the config, so it's on when outside the recording window too.
        release_wake_hold("not in medium power")

    from piclassifier.piclassify import main

    main(parse_file=parse_file)


def serve_model():
    from piclassifier.servemodel import main

    main()


def postprocess_watcher():
    from piclassifier.postprocess import main

    main()


def dbus_listener():
    from piclassifier.dbuslistener import main

    main()
