// Shadow only: connect a new input channel to its call context.
    const W=Java.use('android.view.WindowManagerGlobal');
    for (const add of W.addView.overloads) {
      add.implementation=function(...args) {
        const tid=Process.getCurrentThreadId();
        const tag=origin && origin.tid===tid ? origin : null;
        const result=add.call(this,...args);
        try {
          const root=Java.cast(this.mRoots.value.get(this.mViews.value.indexOf(args[0])),Java.use("android.view.ViewRootImpl"));
          const receiver=root.mInputEventReceiver.value;
          const channel=Java.cast(receiver,Java.use("android.view.InputEventReceiver")).mInputChannel.value;
          send({phase:'window',tid,tag,click:active && active.id,channel:String(channel.getName())});
        } catch(e) {send({phase:'window_error',error:String(e),tag});}
        return result;
      };
    }
